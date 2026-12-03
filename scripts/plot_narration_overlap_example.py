#!/usr/bin/env python
"""Plot the first observed overlapping narration pair from a measured report."""
import argparse
import json
from pathlib import Path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,required=True,help='one video from the actual TTS overlap report')
    parser.add_argument('--output',type=Path,required=True,help='filename stem for PDF and PNG')
    args=parser.parse_args()
    video=json.loads(args.input.read_text())
    rows=sorted(video['rows'],key=lambda r:r['start'])
    pair=next(((a,b) for a,b in zip(rows,rows[1:]) if a['end']>b['start']),None)
    if pair is None: raise ValueError('no measured overlap to plot')
    a,b=pair;start=max(a['start'],b['start']);end=min(a['end'],b['end'])
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':11,'pdf.fonttype':42})
    fig,ax=plt.subplots(figsize=(8,3.0))
    for row,y,color in [(a,1,'#2369a1'),(b,0,'#22816a')]:
        ax.barh(y,row['duration'],left=row['start'],height=.42,color=color)
        ax.text(row['start'],y+.29,f"{row['start']:.1f} s",ha='left',fontsize=10)
        ax.text(row['end'],y+.29,f"{row['end']:.1f} s",ha='right',fontsize=10)
    ax.axvspan(start,end,color='#b73638',alpha=.17)
    ax.annotate(f'{end-start:.2f} s simultaneous narration',xy=((start+end)/2,.5),
                xytext=(.5,.94),textcoords='axes fraction',ha='center',color='#942b30',
                arrowprops={'arrowstyle':'->','color':'#942b30'})
    ax.set_yticks([1,0],['Description 1','Description 2'])
    ax.set_xlim(min(a['start'],b['start'])-2,max(a['end'],b['end'])+2)
    ax.set_ylim(-.55,1.9);ax.set_xlabel('Video time (seconds)')
    ax.set_title('Avoiding dialogue does not prevent descriptions overlapping',fontsize=12,pad=13)
    for side in ('top','right','left'):ax.spines[side].set_visible(False)
    ax.tick_params(axis='y',length=0);ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True)
    speech=sum(r['speech_overlap_seconds']['union'] for r in pair)
    fig.text(.5,.01,f"Measured Piper speech at 1.2x speed. Detected dialogue collision in this pair: {speech:.2f} s.",
             ha='center',fontsize=9,color='#555555')
    fig.tight_layout(rect=(0,.06,1,1))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    for suffix in ('.png','.pdf'):fig.savefig(args.output.with_suffix(suffix),dpi=180,bbox_inches='tight')
    print(json.dumps({'video_id':video['video_id'],'ids':[a['id'],b['id']],
                      'simultaneous_seconds':end-start,'detected_speech_collision_seconds':speech}))


if __name__=='__main__':main()
