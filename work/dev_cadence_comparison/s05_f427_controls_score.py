from pathlib import Path
import numpy as np,pandas as pd
out=Path(__file__).resolve().parent
frames=pd.read_csv(out/'s05_f427_controls_prescore.csv').oldF
audit=out.parent/'landing_blind_study_v2/private/twente_development_tolerance_v1'
gt=pd.read_csv(audit/'private_development_contacts.csv').query("subject=='Subj05' and run==99 and side=='right'").video_clock_s.to_numpy()
rows=[]
for n in frames:
 ts=(np.array([n,n-1])-1)/33
 nearest=np.argmin(abs(ts[:,None]-gt),axis=1);assert nearest[0]==nearest[1]
 errs=(ts-gt[nearest])*1000
 rows.append([n,n-1,nearest[0]+1,*errs])
scores=pd.DataFrame(rows,columns=['old','heel','trial_contact','base_error_ms','heel_error_ms'])
scores.to_csv(out/'s05_f427_controls_scored.csv',index=False);print(scores.round(2))
