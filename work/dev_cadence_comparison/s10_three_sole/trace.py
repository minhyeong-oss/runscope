from raw import *
# Guide polylines of the visible lower sole, read from raw panels without the belt overlay.
# x is relative to the displayed shoe crop, y in native frame coordinates.
guides={
476: [(52,805),(83,819),(119,825),(158,824),(197,820),(236,806)],
477: [(81,788),(108,807),(143,819),(181,826),(216,830),(245,828)],
478: [(84,787),(107,805),(140,818),(180,828),(216,840),(238,839)],
479: [(80,793),(102,810),(135,823),(180,836),(217,846),(242,844)],
480: [(63,828),(92,838),(121,845),(164,846),(215,847),(251,843)],
481: [(60,832),(86,841),(119,845),(161,847),(206,846),(247,838)],
482: [(53,840),(85,846),(119,847),(159,847),(200,845),(241,831)],
483: [(51,840),(80,845),(116,847),(153,847),(193,840),(235,827)],
642: [(47,802),(77,813),(110,820),(152,820),(194,812),(232,794)],
643: [(81,786),(106,802),(143,813),(183,822),(217,824),(244,818)],
644: [(86,782),(111,802),(146,815),(180,825),(213,834),(239,835)],
645: [(79,788),(99,806),(136,820),(179,831),(214,840),(236,841)],
646: [(61,808),(83,829),(115,839),(163,844),(211,845),(242,840)],
647: [(57,831),(87,839),(121,844),(166,846),(210,845),(246,838)],
648: [(48,837),(82,844),(116,847),(156,847),(203,844),(240,833)],
649: [(55,836),(83,843),(119,846),(156,846),(198,842),(236,828)],
685: [(45,799),(74,812),(112,820),(151,825),(197,821),(234,808)],
686: [(81,783),(108,803),(144,815),(182,824),(216,831),(238,830)],
687: [(85,783),(109,803),(143,817),(180,828),(216,838),(238,839)],
688: [(79,792),(99,809),(136,824),(178,836),(215,844),(240,845)],
689: [(64,826),(89,837),(120,843),(165,846),(212,846),(245,842)],
690: [(58,834),(87,841),(120,845),(163,846),(210,845),(245,838)],
691: [(56,838),(84,844),(116,846),(158,847),(202,845),(239,830)],
692: [(54,836),(84,843),(119,846),(156,846),(198,838),(236,826)]}
m,b=pd.read_csv(d.parent/'s10_belt_visual/locked_line.csv').iloc[0]
rows=[];edges=[]
for r in t.itertuples():
 g=np.array(guides[r.frame]);x=np.arange(g[0,0],g[-1,0]+1);y=np.interp(x,g[:,0],g[:,1]);xx=x+r.x-220
 im=cv2.GaussianBlur(cv2.cvtColor(frame(r.frame),cv2.COLOR_BGR2GRAY),(5,5),1).astype(float)
 choices=y.round().astype(int)[None,:]+np.arange(-3,4)[:,None]
 contrast=im[choices-2,xx]-im[choices+2,xx]
 yy=choices[np.argmax(contrast,axis=0),np.arange(len(x))];yy=pd.Series(yy).rolling(7,center=True,min_periods=1).median().to_numpy()
 gap=m*xx+b-yy
 region=np.array_split(np.arange(len(x)),3)
 vals=[gap[a].min() for a in region]
 heel=m*r.x+b-r.y
 rows.append([r.clip,r.frame,heel,*vals,min(heel,*vals)])
 edges.extend(zip(np.repeat(r.frame,len(xx)),xx,yy,gap))
p=pd.DataFrame(rows,columns=['clip','frame','heel','toe','mid','rear_edge','whole']);p.to_csv(d/'gaps.csv',index=False)
pd.DataFrame(edges,columns=['frame','x','y','gap']).to_csv(d/'edge.csv',index=False)
calls=[]
for c,a in p.groupby('clip'):
 for k in ['heel','toe','mid','rear_edge','whole']:
  q=a[k].le(5);pair=q&q.shift(-1,fill_value=False)&a.frame.diff(-1).eq(-1)
  calls.append([c,k,a.loc[q,'frame'].min(),a.loc[pair,'frame'].min()])
out=pd.DataFrame(calls,columns=['clip','region','first_within','candidate']);out.to_csv(d/'locked.csv',index=False);print(out.to_string(index=False));print(p.round(1).to_string(index=False))
