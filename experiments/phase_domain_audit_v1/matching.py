from functools import lru_cache
def match(a,b,limit):
    @lru_cache(None)
    def best(i,j):
        if i==len(a) or j==len(b):return (0,0,())
        opts=[best(i+1,j),best(i,j+1)]
        err=abs(a[i]-b[j])
        if err<=limit:
            n,v,p=best(i+1,j+1)
            opts.append((n+1,v-err,((i,j),)+p))
        return max(opts,key=lambda x:x[:2])
    return best(0,0)[2]


