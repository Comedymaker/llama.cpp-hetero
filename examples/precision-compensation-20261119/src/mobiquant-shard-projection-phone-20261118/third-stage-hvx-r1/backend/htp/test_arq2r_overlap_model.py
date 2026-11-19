"""Host-only schedule model: ping-pong slot/worker coverage and global tile offsets."""
for nk in (128,352):
    for nct in (1,2,3,11,32,128,352):
        for chunk in (1,2,3,7,16,32):
            for threads in (1,2,3,6,10):
                slots=[None,None]
                slots[0]=(0,min(chunk,nct)*nk)
                for ct in range(0,nct,chunk):
                    index=ct//chunk; slot=index%2
                    count=min(chunk,nct-ct)*nk; first=ct*nk
                    assert slots[slot]==(first,count)
                    nxt=ct+chunk
                    if nxt<nct:
                        nxt_count=min(chunk,nct-nxt)*nk
                        participants=min(threads,count+1)
                        if participants>1:
                            workers=participants-1
                            intervals=[(count*i//workers,count*(i+1)//workers) for i in range(workers)]
                            assert intervals[0][0]==0 and intervals[-1][1]==count
                            assert all(intervals[i][1]==intervals[i+1][0] for i in range(len(intervals)-1))
                        slots[(index+1)%2]=(nxt*nk,nxt_count)
                    # Every decoded tile refers to its original absolute K tile,
                    # including a split across N chunks and multiworker boundaries.
                    for local in (0,count//2,count-1):
                        absolute=first+local
                        assert absolute%nk==local%nk
                        assert absolute//nk==ct+local//nk
print('ARQ2R ping-pong scheduling and absolute K tile model: PASS')
