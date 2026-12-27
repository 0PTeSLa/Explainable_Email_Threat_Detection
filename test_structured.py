from scanner import *
import os,tempfile,shap
root=Path.cwd()
with tempfile.TemporaryDirectory(dir=root) as tmp:
    try:
        os.chdir(tmp)
        for k in ['url','sender']:
            values=[('a@' if k=='sender' else 'https://')+('long-verify-login-' if i%2 else 'x')+str(i)+'.com' for i in range(120)]
            pd.DataFrame({'value':values,'label':[i%2 for i in range(120)]}).to_csv('fixture.csv',index=False)
            model,X=fit_structured(k,'fixture.csv')
            assert shap.TreeExplainer(model)(X.iloc[:3]).values.shape==(3,X.shape[1])
            print(k,structured(features(values[0],k),k,[]))
    finally: os.chdir(root)

