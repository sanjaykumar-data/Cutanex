import os
from PIL import Image, ImageDraw, ImageFilter
import random
import shutil

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IMAGES_DIR = os.path.join(BASE_DIR, 'data', 'images')

# More detailed color profiles per class
CLASS_PROFILES = {
    'akiec': {'colors': [(200,150,150),(210,140,130),(190,160,160)], 'shape': 'irregular'},
    'bcc':   {'colors': [(220,130,140),(230,120,130),(215,135,145)], 'shape': 'round'},
    'bkl':   {'colors': [(160,110,80),(150,100,70),(170,120,90)],   'shape': 'multi'},
    'df':    {'colors': [(180,130,110),(170,120,100),(190,140,120)], 'shape': 'round'},
    'mel':   {'colors': [(40,25,25),(50,30,20),(35,20,20)],          'shape': 'irregular'},
    'nv':    {'colors': [(100,65,45),(110,70,50),(95,60,40)],        'shape': 'round'},
    'vasc':  {'colors': [(190,30,30),(200,40,40),(180,25,25)],       'shape': 'small_multi'}
}


def draw_irregular_lesion(draw, cx, cy, rx, ry, color):
    """Draw an irregular polygon lesion."""
    import math
    points = []
    for i in range(0, 360, 20):
        angle = math.radians(i)
        noise_x = random.randint(-10, 10)
        noise_y = random.randint(-10, 10)
        x = cx + int((rx + noise_x) * math.cos(angle))
        y = cy + int((ry + noise_y) * math.sin(angle))
        points.append((x, y))
    draw.polygon(points, fill=color)


def draw_multi_lesion(draw, cx, cy, base_color):
    """Draw multiple small dots."""
    for _ in range(random.randint(3, 7)):
        ox = random.randint(-30, 30)
        oy = random.randint(-30, 30)
        r = random.randint(5, 15)
        c = tuple(max(0, min(255, v + random.randint(-15, 15))) for v in base_color)
        draw.ellipse((cx+ox-r, cy+oy-r, cx+ox+r, cy+oy+r), fill=c)


def generate_synthetic_dataset(images_per_class=200):
    """Generate a larger, more varied synthetic dataset."""
    # Clear old images
    if os.path.exists(IMAGES_DIR):
        shutil.rmtree(IMAGES_DIR)

    print(f"Generating {images_per_class} images per class ({images_per_class * len(CLASS_PROFILES)} total)...")
    os.makedirs(IMAGES_DIR, exist_ok=True)

    total_created = 0
    for label, profile in CLASS_PROFILES.items():
        class_dir = os.path.join(IMAGES_DIR, label)
        os.makedirs(class_dir, exist_ok=True)

        for i in range(images_per_class):
            # Random skin background with texture variation
            skin_r = random.randint(200, 255)
            skin_g = random.randint(170, 220)
            skin_b = random.randint(140, 185)
            img = Image.new('RGB', (224, 224), color=(skin_r, skin_g, skin_b))

            # Add subtle skin texture noise
            pixels = img.load()
            for px in range(0, 224, 4):
                for py in range(0, 224, 4):
                    noise = random.randint(-8, 8)
                    r, g, b = pixels[px, py]
                    pixels[px, py] = (
                        max(0, min(255, r + noise)),
                        max(0, min(255, g + noise)),
                        max(0, min(255, b + noise))
                    )

            draw = ImageDraw.Draw(img)

            base_color = random.choice(profile['colors'])
            color = tuple(max(0, min(255, v + random.randint(-15, 15))) for v in base_color)

            cx = random.randint(70, 154)
            cy = random.randint(70, 154)
            rx = random.randint(25, 60)
            ry = random.randint(25, 60)

            shape = profile['shape']

            if shape == 'irregular':
                draw_irregular_lesion(draw, cx, cy, rx, ry, color)
                # Add darker center
                center_color = tuple(max(0, v - 25) for v in color)
                draw.ellipse((cx-rx//3, cy-ry//3, cx+rx//3, cy+ry//3), fill=center_color)
            elif shape == 'round':
                draw.ellipse((cx-rx, cy-ry, cx+rx, cy+ry), fill=color)
            elif shape == 'multi':
                draw_multi_lesion(draw, cx, cy, color)
            elif shape == 'small_multi':
                for _ in range(random.randint(5, 10)):
                    ox, oy = random.randint(-40, 40), random.randint(-40, 40)
                    r = random.randint(3, 10)
                    draw.ellipse((cx+ox-r, cy+oy-r, cx+ox+r, cy+oy+r), fill=color)

            # Slight blur to look more natural
            if random.random() > 0.5:
                img = img.filter(ImageFilter.GaussianBlur(radius=0.8))

            img_path = os.path.join(class_dir, f"{label}_{i:04d}.jpg")
            img.save(img_path, quality=90)
            total_created += 1

        print(f"  {label}: {images_per_class} images done")

    print(f"\nTotal: {total_created} images across {len(CLASS_PROFILES)} classes")
    print(f"Location: {IMAGES_DIR}")


if __name__ == '__main__':
    generate_synthetic_dataset(images_per_class=200)
