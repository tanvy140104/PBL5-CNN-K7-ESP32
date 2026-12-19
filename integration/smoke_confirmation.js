"use strict";
// Deployment heuristic, not a replacement for validation or training on room backgrounds.
window.CNNSmokeConfirmation = class {
  constructor(required=3,maxGapMs=5000,minIoU=0.2) {
    this.required=required;this.maxGapMs=maxGapMs;this.minIoU=minIoU;this.reset();
  }
  reset() { this.tracks=[];this.lastTime=null; }
  static iou(a,b) {
    const w=Math.max(0,Math.min(a[2],b[2])-Math.max(a[0],b[0]));
    const h=Math.max(0,Math.min(a[3],b[3])-Math.max(a[1],b[1]));
    const area=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-w*h;
    return area>0?w*h/area:0;
  }
  update(detections,now=Date.now()) {
    if(this.lastTime===null||now-this.lastTime>this.maxGapMs||now<this.lastTime)this.reset();
    const previous=this.tracks;const used=new Set();const next=[];
    for(const item of detections.filter(d=>d.name==='smoke')) {
      const box=item.box_xyxy;
      if(!Array.isArray(box)||box.length!==4||!box.every(Number.isFinite))continue;
      let best=-1;let overlap=this.minIoU;
      previous.forEach((track,index)=>{const score=window.CNNSmokeConfirmation.iou(box,track.box);if(!used.has(index)&&score>=overlap){best=index;overlap=score;}});
      const streak=best<0?1:previous[best].streak+1;
      if(best>=0)used.add(best);
      next.push({box:[...box],streak});
    }
    this.tracks=next;this.lastTime=now;
    const streak=Math.max(0,...next.map(t=>t.streak));
    return {confirmed:streak>=this.required,streak,required:this.required};
  }
};
