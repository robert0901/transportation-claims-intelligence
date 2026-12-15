"""Train on historical intake text, evaluate on unseen template families, score a separate queue."""
from pathlib import Path
import re
import json
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
THRESHOLD = .54
MODEL_VERSION = "v2_word_character"
LABELS=['backing','intersection','lane_change','rear_end','rollover']
RULES={'backing':r'\b(backed|backing|revers\w*|backward|rearward)\b','intersection':r'\b(intersection|junction|crossroads|crossing|signal|yield|stop sign)\b','lane_change':r'\b(lane|merg\w*|sideswip\w*|lateral\w*)\b','rear_end':r'\b(rear.end\w*|ahead|behind|back bumper|vehicle in front|lead vehicle)\b','rollover':r'\b(overturn\w*|rollover|rolled|roll over|tipped|tip\w*|onto its side)\b'}

def validate(df):
    assert df.claim_id.is_unique and df.claim_id.notna().all()
    assert df.narrative.fillna('').str.strip().ne('').all()
    assert df[['paid_loss','outstanding_reserve','incurred_loss']].ge(0).all().all()
    assert np.allclose(df.paid_loss+df.outstanding_reserve,df.incurred_loss,atol=.011,rtol=0)
    assert df.loc[df.claim_status=='closed','outstanding_reserve'].eq(0).all()
    assert set(df.split)=={'train','holdout','scoring'}
    assert df.loc[df.split=='scoring','accident_type'].isna().all()
    historical=df[df.split!='scoring']; assert historical.accident_type.isin(LABELS).all()
    assert not set(df.loc[df.split=='train','template_family']) & set(df.loc[df.split=='holdout','template_family'])
    pd.to_datetime(df.loss_date,errors='raise')

def baseline(text):
    matches=[k for k,v in RULES.items() if re.search(v,text,re.I)]
    return matches[0] if len(matches)==1 else 'unknown'

def injury_signal(text):
    if re.search(r'\b(reported neck pain|reported an injury|medical attention was requested)\b',text,re.I): return 'mentioned'
    if re.search(r'\b(no injuries reported|no medical treatment requested)\b',text,re.I): return 'negative_mention'
    return 'unknown'

def build_model():
    return Pipeline([('tfidf',TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True)),('classifier',LogisticRegression(max_iter=1000,random_state=42))])

def build_v2_model():

    features = FeatureUnion([
        ("word", TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=2,
            sublinear_tf=True
        )),

        ("character", TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            min_df=2,
            sublinear_tf=True
        ))
    ])

    return Pipeline([
        ("features", features),

        ("classifier", LogisticRegression(
            max_iter=1000,
            random_state=42
        ))
    ])

def run():
    data=ROOT/'data'; reports=ROOT/'reports'; figs=reports/'figures'; figs.mkdir(parents=True,exist_ok=True)
    df=pd.read_csv(data/'claims_raw.csv'); validate(df)
    train=df[df.split=='train'].copy(); hold=df[df.split=='holdout'].copy(); score=df[df.split=='scoring'].copy()
    # Remove exact narrative duplicates across train/holdout; ambiguous canned phrases can recur.
    # Keep holdout intact; drop matching training text, report removal explicitly.
    overlap=train.narrative.isin(set(hold.narrative)); removed=int(overlap.sum()); train=train.loc[~overlap].copy()
    assert not set(train.narrative)&set(hold.narrative)
    model = build_v2_model(); model.fit(train.narrative,train.accident_type)
    hp=model.predict_proba(hold.narrative); pred=model.classes_[hp.argmax(axis=1)]; conf=hp.max(axis=1)
    actual=hold.accident_type; rule=hold.narrative.map(baseline); accepted=conf>=THRESHOLD
    metrics={'train_rows':len(train),'holdout_rows':len(hold),'scoring_rows':len(score),'train_rows_removed_exact_overlap':removed,'accuracy':float(accuracy_score(actual,pred)),'macro_f1':float(f1_score(actual,pred,labels=LABELS,average='macro',zero_division=0)),'rule_baseline_accuracy':float(accuracy_score(actual,rule)),'rule_baseline_macro_f1':float(f1_score(actual,rule,labels=LABELS,average='macro',zero_division=0)),'review_threshold':THRESHOLD,'holdout_auto_classification_coverage':float(accepted.mean()),'holdout_accepted_accuracy':float(accuracy_score(actual[accepted],pred[accepted])) if accepted.any() else None}
    (reports/'metrics.json').write_text(json.dumps(metrics,indent=2))
    pd.DataFrame(classification_report(actual,pred,labels=LABELS,output_dict=True,zero_division=0)).T.to_csv(reports/'classification_report.csv')
    pd.DataFrame({'claim_id':hold.claim_id,'actual':actual,'prediction':pred,'model_score':conf,'rule_prediction':rule,'accepted':accepted}).to_csv(reports/'holdout_predictions.csv',index=False)
    cm=confusion_matrix(actual,pred,labels=LABELS); pd.DataFrame(cm,index=LABELS,columns=LABELS).to_csv(reports/'confusion_matrix.csv')
    p=model.predict_proba(score.narrative); score['predicted_accident_type']=model.classes_[p.argmax(axis=1)]; score['model_score']=p.max(axis=1)
    score['injury_signal']=score.narrative.map(injury_signal)
    score['reported_category']=np.where(score.model_score>=THRESHOLD,score.predicted_accident_type,'unclassified')
    score['review_priority']=np.where((score.model_score<THRESHOLD)|(score.injury_signal=='mentioned')|(score.injury_signal=='unknown')|(score.incurred_loss>=50000),'human_review','standard_review')
    score['review_reason']=score.apply(lambda r:'; '.join([reason for condition,reason in [(r.model_score<THRESHOLD,'low_model_score'),(r.injury_signal=='mentioned','injury_mentioned'),(r.injury_signal=='unknown','injury_unknown'),(r.incurred_loss>=50000,'incurred_ge_50000')] if condition]) or 'none',axis=1)
    score=score.drop(columns=['accident_type','template_family','split']); score.to_csv(data/'claims_enriched.csv',index=False)
    summary=score.groupby('reported_category').agg(claim_count=('claim_id','size'),total_incurred=('incurred_loss','sum'),avg_severity=('incurred_loss','mean'),outstanding_reserves=('outstanding_reserve','sum'),review_count=('review_priority',lambda x:(x=='human_review').sum())).reset_index().sort_values('total_incurred',ascending=False)
    summary.to_csv(reports/'category_summary.csv',index=False,float_format='%.2f')
    assert summary.claim_count.sum()==len(score)
    assert np.isclose(summary.total_incurred.sum(),score.incurred_loss.sum())
    fig,ax=plt.subplots(figsize=(8,6)); im=ax.imshow(cm,cmap='Blues'); ax.set_xticks(range(5),LABELS,rotation=35,ha='right'); ax.set_yticks(range(5),LABELS); ax.set(xlabel='Predicted',ylabel='Actual',title='Held-out narrative classification (synthetic)');
    for i in range(5):
        for j in range(5): ax.text(j,i,cm[i,j],ha='center',va='center',color='white' if cm[i,j]>cm.max()/2 else 'black')
    fig.colorbar(im); fig.tight_layout(); fig.savefig(figs/'confusion_matrix.png',dpi=150); plt.close(fig)
    for field,title,filename in [('avg_severity','Mean incurred loss by reported category ($)','severity.png'),('claim_count','Scoring queue: claim counts by reported category','claim_counts.png'),('total_incurred','Scoring queue: total incurred loss ($)','total_incurred.png')]:
        s=summary.sort_values(field); fig,ax=plt.subplots(figsize=(8,4)); ax.barh(s.reported_category,s[field]); ax.set_title(title+'\nSynthetic claims; unclassified retained'); ax.ticklabel_format(axis='x',style='plain'); fig.tight_layout(); fig.savefig(figs/filename,dpi=150); plt.close(fig)
    classified=summary[summary.reported_category!='unclassified']; top=classified.iloc[0] if len(classified) else None
    review=int((score.review_priority=='human_review').sum()); unclass=int((score.reported_category=='unclassified').sum());
    finding=f"Among classified claims, {top.reported_category} has the largest aggregate incurred loss (${top.total_incurred:,.0f})." if top is not None else 'No claims passed the illustrative score threshold.'
    (reports/'executive_summary.md').write_text(f'''# Transportation claims intelligence — synthetic pilot\n\n## Objective\nTest whether intake narratives can be transformed into accident categories for analyst review. This is an independent portfolio demonstration, not a Reserv assignment or production evaluation.\n\n## Results\n- {len(train):,} training rows after excluding {removed:,} exact narrative overlaps with holdout; {len(hold):,} holdout claims; {len(score):,} separate scoring claims.\n- Held-out accuracy: {metrics['accuracy']:.1%}; macro F1: {metrics['macro_f1']:.3f}. Keyword baseline accuracy: {metrics['rule_baseline_accuracy']:.1%}; macro F1: {metrics['rule_baseline_macro_f1']:.3f}.\n- At the illustrative {THRESHOLD:.0%} model-score cutoff, holdout classification coverage is {accepted.mean():.1%}. Scores are not calibrated probabilities of correctness.\n- Scoring queue incurred loss: ${score.incurred_loss.sum():,.2f}; {unclass:,} unclassified claims; {review:,} flagged for human review by transparent rules.\n- {finding}\n\n## Recommendations\n1. Pilot narrative coding as an assistive workflow with adjuster confirmation, especially for low-score and incomplete narratives.\n2. Review category-level losses alongside claim counts; no exposure data means claim frequency rates cannot be calculated.\n3. Obtain real de-identified, independently labeled intake narratives and test across time, client and adjuster before deployment.\n\n## Limitations\nLoss distributions and injury probabilities were intentionally simulated by category, so apparent loss drivers reflect generator assumptions, not empirical insurance findings. Template families are separated and exact train/holdout duplicates removed, but synthetic language is still repetitive. The rule-based injury extractor only recognizes a few phrases and negative mentions are not proof of no injury. Review priority is an illustrative analyst queue, not a coverage, liability, medical or settlement decision. Financial values are a synthetic snapshot and must not be treated as intake-time features; they are used only for downstream reporting and current-snapshot review.\n''')
    print(json.dumps(metrics,indent=2)); print(summary.to_string(index=False))

if __name__=='__main__': run()
