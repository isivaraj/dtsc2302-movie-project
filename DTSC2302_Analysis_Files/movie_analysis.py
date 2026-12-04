from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
p=Path(__file__).resolve().parent
df=pd.read_csv(p/'tmdb_movies_clean.csv')
df['release_year']=pd.to_datetime(df.release_date).dt.year
print(df.describe().to_string()); print(df.release_year.value_counts()); print(df[['budget','revenue','rating']].corr())
X=df[['budget']]/1e6
cv=KFold(5,shuffle=True,random_state=42)
rows=[]
for target in ['revenue','rating']:
 y=df[target]/(1e6 if target=='revenue' else 1)
 for name,model in [('Mean baseline',DummyRegressor()),('Linear regression',LinearRegression()),('Decision tree',DecisionTreeRegressor(max_depth=3,random_state=42)),('Random forest',RandomForestRegressor(n_estimators=200,max_depth=4,random_state=42))]:
  pred=cross_val_predict(model,X,y,cv=cv)
  rows.append([target,name,mean_absolute_error(y,pred),np.sqrt(mean_squared_error(y,pred)),r2_score(y,pred)])
  if name=='Linear regression':
   model.fit(X,y); print(target,'slope',model.coef_, 'intercept',model.intercept_)
   fig,ax=plt.subplots(figsize=(6,3.4)); ax.scatter(pred,y-pred,alpha=.75);ax.axhline(0,color='gray');ax.set(xlabel='Out-of-fold prediction',ylabel='Actual minus predicted',title=f'{target.title()} residuals: linear regression');fig.tight_layout();fig.savefig(p/f'{target}_residuals.png',dpi=150);plt.close(fig)
metrics=pd.DataFrame(rows,columns=['Target','Model','MAE','RMSE','R2']);metrics.to_csv(p/'model_metrics.csv',index=False);print(metrics.to_string(index=False))
for col in ['revenue','rating']:
 fig,ax=plt.subplots(figsize=(6,3.4));ax.scatter(X.budget,df[col]/(1e6 if col=='revenue' else 1),alpha=.75);ax.set(xlabel='Budget ($ millions)',ylabel='Revenue ($ millions)' if col=='revenue' else 'Audience rating (0–10)',title=f'Budget versus {col}');fig.tight_layout();fig.savefig(p/f'budget_vs_{col}.png',dpi=150);plt.close(fig)
for col in ['budget','revenue','rating']:
 fig,ax=plt.subplots(figsize=(6,3.4));ax.hist(df[col]/(1e6 if col!='rating' else 1),bins=12,edgecolor='white');ax.set(xlabel=f'{col.title()}'+(' ($ millions)' if col!='rating' else ' (0–10)'),ylabel='Movie count',title=f'Distribution of {col}');fig.tight_layout();fig.savefig(p/f'{col}_distribution.png',dpi=150);plt.close(fig)
