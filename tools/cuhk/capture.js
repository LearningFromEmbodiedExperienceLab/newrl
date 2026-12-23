async function send(name,body){
 await fetch(location.pathname,{method:'POST',headers:{'X-File':name},body})
}
async function captureSite(){
 await Promise.all([leafImage.decode(),ambientImage.decode(),skyImage.decode()]);
 skymap.needsUpdate=true;lighting(0);localFoliage=true;
 const chapel=siteId==='chapel', az=chapel?.133:0;
 const origin=chapel?V(1,30.16,503):V(-175,102.15,112);
 const local=(x,y,z)=>V(x,z,-y).applyAxisAngle(V(0,1,0),-az).add(origin);
 renderer.setPixelRatio(1);renderer.setSize(768,768,false);
 camera.aspect=1;camera.fov=90;camera.updateProjectionMatrix();
 for(let k=0;k<2;k++){
   lighting(k);
   for(let face=0;face<4;face++){
     const angle=face*PI/2;
     camera.position.copy(origin);
     camera.lookAt(local(cos(angle),sin(angle),0));camera.updateMatrixWorld();
     renderer.render(scene,camera);
     await send('sky'+(4*k+face)+'.png',await new Promise(resolve=>canvas.toBlob(resolve)))
   }
 }
 lighting(0);
 if(chapel)chapelIII();else{mall();boulevardIII()}
 for(const [i,tex] of (window.stoneMaps||[]).entries()){
   await send('material'+i+'.png',await new Promise(resolve=>tex.image.toBlob(resolve)))
 }
 flush();scene.updateMatrixWorld(true);
 let parts=[];
 scene.traverseVisible(o=>{
   if(!o.isMesh||!o.parent.parent)return;
   const geo=o.geometry,m=o.material,attr=geo.attributes;
   const transforms=[],tints=[];
   const matrix=new T.Matrix4(),color=new T.Color();
   for(let i=0;i<(o.isInstancedMesh?o.count:1);i++){
     if(o.isInstancedMesh)o.getMatrixAt(i,matrix);
     if(o.instanceColor)o.getColorAt(i,color);
     transforms.push(...matrix.clone().premultiply(o.matrixWorld).elements);
     tints.push(...color.clone().multiply(m.color||C(0xffffff)).toArray())
   }
   parts.push({pos:Array.from(attr.position.array),idx:geo.index?Array.from(geo.index.array):null,
    colors:attr.color?Array.from(attr.color.array):null,transforms,tints,
    map:!!m.map,transparent:m.transparent,alpha:m.alphaTest,opacity:m.opacity,
    type:geo.type,material:m.type,shader:m.customProgramCacheKey().slice(0,45)})
 });
 const shots=chapel?[[30,0,0],[27,-1,.1],[24,1,-.12],[21,0,0],[19,-4,-.55],[20,1,PI]]:[[185,0,0],[96,-2,0],[38,2,0],[16,0,0],[9,-4,.34],[70,1,PI]];
 await send('scene.json',JSON.stringify({parts,leafCards,site:siteId,shots,az,origin:origin.toArray(),sun:modes[0].sun,dusk:modes[1].sun}));
 plantCrowns();
 renderer.setPixelRatio(1);renderer.setSize(640,480,false);
 camera.near=.02;camera.aspect=4/3;camera.fov=2*Math.atan(.75)/rad;camera.updateProjectionMatrix();
 for(const [i,[x,y,angle]] of shots.entries()){
   camera.position.copy(local(x,y,1.45));
   camera.lookAt(local(x-cos(angle),y-sin(angle),1.45));camera.updateMatrixWorld();
   updateShadow(camera.position.x,origin.y,camera.position.z,12);develop();
   await send('view'+i+'.png',await new Promise(resolve=>canvas.toBlob(resolve)))
 }
 await send('done','Site captured')
}
captureSite().catch(e=>send('error',String(e)+' '+e.stack))
