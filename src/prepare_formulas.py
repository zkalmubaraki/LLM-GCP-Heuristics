"""Read every answer with the uniform reader and write formulas.pkl / formulas.csv / F_llm.pkl."""
import pickle, pandas as pd, reader
d = pd.DataFrame(reader.all_answers(reader.os.path.join(reader.os.path.dirname(reader.os.path.dirname(reader.os.path.abspath(reader.__file__))), 'llm_outputs')))
d['fid'] = d.apply(lambda r: f"{r.stage}|{r.model}|{r.run}|{r.idx}", axis=1)
d.to_pickle('formulas.pkl'); d.drop(columns=['coef']).to_csv('formulas.csv', index=False)
pickle.dump([(r.fid, r.coef) for r in d.itertuples() if r.linear], open('F_llm.pkl', 'wb'))
v = d.groupby(['stage', 'model', 'run']).violation.first()
print('formulas', len(d), 'linear', int(d.linear.sum()), 'format violations', int(v.sum()), v[v].reset_index().groupby('model').size().to_dict())
