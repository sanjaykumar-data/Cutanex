"""Local preflight and post-fit replay. Run with private directory as argv[1]."""
from audited_fusion import *
from sklearn.metrics import accuracy_score,balanced_accuracy_score
db=sqlite3.connect(root/'fed.sqlite')
ids=json.loads((root/'exclude.json').read_text())
rows=audit(db,ids)
for bad in [ids[:-1],ids[1:]+[ids[1]],ids[1:]+[rows['test'][0][0]]]:
    try:
        audit(db,bad)
    except ValueError:
        continue
    raise AssertionError('Invalid exclusion list accepted')
x,y,_=load_split(rows,'train',set(ids))
assert len(y)==18513
for k,s,e,w in specs:
    sc,model=joblib.load(root/f'clean_{k}_{s}.joblib')
    assert sc.n_samples_seen_==len(y)
    np.testing.assert_allclose(sc.mean_,inputs(x,k).mean(axis=0,dtype='float64'),atol=1e-7)
    assert model.t_==len(y)*e
v,z,_=load_split(rows,'test',set(ids))
probs=predict(v)
np.testing.assert_allclose(probs.sum(axis=1),1,atol=1e-5)
p=probs.argmax(1)
report=json.loads((root/'clean_metrics.json').read_text())
assert report['confusion']==confusion_matrix(z,p).tolist()
assert report['accuracy']==accuracy_score(z,p)
assert np.isclose(report['balanced'],balanced_accuracy_score(z,p))
print('Verified exclusion guards, seven fitted scalers, training steps and predictions')
