"""
Extract PyTorch model weights from .pth directly via zip + raw binary read.
The .pth is a zip file where data/N files are raw float32 tensor buffers.
We parse data.pkl to get tensor shapes and which data/N each tensor uses,
then read the raw bytes and reshape.
"""
import zipfile, pickle, io, json, struct
import numpy as np
import os

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'models', 'skin_disease_cnn.pth')
NPZ_PATH   = os.path.join(BASE_DIR, 'models', 'skin_disease_weights.npz')
META_PATH  = os.path.join(BASE_DIR, 'models', 'skin_disease_meta.json')

DTYPE_MAP = {
    'FloatStorage':  ('f', np.float32,  4),
    'DoubleStorage': ('d', np.float64,  8),
    'HalfStorage':   ('e', np.float16,  2),
    'LongStorage':   ('l', np.int64,    8),
    'IntStorage':    ('i', np.int32,    4),
    'ByteStorage':   ('B', np.uint8,    1),
}

class StorageRef:
    def __init__(self, key, dtype, itemsize):
        self.key      = key
        self.dtype    = dtype
        self.itemsize = itemsize

tensors_registry = {}   # name -> numpy array
storage_registry = {}   # storage key -> raw bytes

def make_storage_class(name, dtype, itemsize):
    class Storage:
        _dtype    = dtype
        _itemsize = itemsize
        _name     = name
        def __init__(self, *a, **k): pass
    Storage.__name__ = name
    return Storage

class PthUnpickler(pickle.Unpickler):
    def __init__(self, f, zf):
        super().__init__(f)
        self._zf = zf

    def find_class(self, module, name):
        # Intercept storage types
        if name in DTYPE_MAP:
            fmt, dtype, itemsize = DTYPE_MAP[name]
            # Return a factory that records the storage reference
            def storage_factory(*args, **kwargs):
                ref = StorageRef(None, dtype, itemsize)
                return ref
            return storage_factory

        if name == '_rebuild_tensor_v2':
            return self._rebuild_tensor_v2
        if name == '_rebuild_from_type_v2':
            return lambda fn, tp, args, state: fn(*args)

        try:
            return super().find_class(module, name)
        except Exception:
            return lambda *a, **k: None

    def persistent_load(self, pid):
        # pid = ('storage', storage_cls_or_name, key_int, location, numel)
        if isinstance(pid, tuple) and len(pid) >= 4:
            storage_type = pid[1] if len(pid) > 1 else None
            key  = pid[2] if len(pid) > 2 else None
            size = pid[4] if len(pid) > 4 else 0

            # Determine dtype
            dtype    = np.float32
            itemsize = 4
            type_name = str(storage_type)
            for k, (_, dt, isz) in DTYPE_MAP.items():
                if k in type_name:
                    dtype    = dt
                    itemsize = isz
                    break

            # Read raw bytes from archive
            archive_key = f'skin_disease_cnn/data/{key}'
            try:
                raw = self._zf.read(archive_key)
                arr = np.frombuffer(raw, dtype=dtype).copy()
            except Exception:
                arr = np.zeros(size, dtype=dtype)

            ref = StorageRef(key, dtype, itemsize)
            ref._data = arr
            return ref
        return None

    def _rebuild_tensor_v2(self, storage, storage_offset, size, stride, req_grad, *args):
        if hasattr(storage, '_data'):
            data = storage._data
            total = 1
            for s in size:
                total *= s
            out = data[storage_offset: storage_offset + total]
            if len(size) > 0:
                # Handle non-contiguous strides by reshaping contiguously
                try:
                    out = out.reshape(size)
                except Exception:
                    out = np.zeros(size, dtype=storage.dtype)
            return out
        return np.zeros(size if size else (1,), dtype=np.float32)


def extract_and_save():
    print(f"Opening {MODEL_PATH}...")
    with zipfile.ZipFile(MODEL_PATH, 'r') as zf:
        pkl_bytes = zf.read('skin_disease_cnn/data.pkl')
        up = PthUnpickler(io.BytesIO(pkl_bytes), zf)
        checkpoint = up.load()

    print(f"Keys: {list(checkpoint.keys())}")
    class_names    = checkpoint.get('class_names', [])
    class_name_map = checkpoint.get('class_name_map', {})
    image_size     = checkpoint.get('image_size', 64)
    state_dict     = checkpoint.get('model_state_dict', {})

    print(f"Classes: {class_names}")
    print(f"State dict entries: {len(state_dict)}")

    weights = {}
    for k, v in state_dict.items():
        if isinstance(v, np.ndarray):
            weights[k] = v
            if v.size > 0 and np.count_nonzero(v) > 0:
                print(f"  [OK] {k}: {v.shape} mean={v.mean():.4f}")
            else:
                print(f"  [ZERO] {k}: {v.shape}")
        else:
            print(f"  [SKIP] {k}: {type(v)}")

    np.savez(NPZ_PATH, **weights)
    print(f"\nSaved {len(weights)} arrays to {NPZ_PATH}")

    meta = {
        'class_names':    class_names,
        'class_name_map': class_name_map,
        'image_size':     image_size,
    }
    with open(META_PATH, 'w') as f:
        json.dump(meta, f, indent=2)
    print(f"Metadata -> {META_PATH}")

if __name__ == '__main__':
    extract_and_save()
