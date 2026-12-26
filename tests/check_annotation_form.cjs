// Exercise the offline form's navigation, label persistence and JSON export.
const fs=require('fs'),vm=require('vm'),assert=require('assert');
const page=fs.readFileSync('reports/extended-validation/Label-Amazon-aspects.html','utf8');
const source=page.split('<script>')[1].split('</script>')[0];
const elements={};const storage={};let exported;
const context={console,setTimeout:()=>{},Set,JSON,Blob:class {constructor(parts){exported=JSON.parse(parts[0]);}},
  URL:{createObjectURL:()=> 'blob:test',revokeObjectURL:()=>{}},
  localStorage:{getItem:k=>storage[k]||null,setItem:(k,v)=>{storage[k]=v}},
  document:{getElementById:id=>elements[id]||(elements[id]={value:'',textContent:''}),createElement:()=>({click(){}})}};
vm.createContext(context);vm.runInContext(source,context);
assert(elements.progress.textContent.includes('Item 1 / 200'));
elements.label.value='positive';elements.label.onchange();elements.next.onclick();
assert(elements.progress.textContent.includes('Item 2 / 200'));
elements.prev.onclick();assert.equal(elements.label.value,'positive');
elements.export.onclick();assert.equal(exported.schema,'shopwise-human-labels-v1');
assert.equal(Object.values(exported.labels).filter(x=>x.label).length,1);
assert(Object.keys(storage).length===1);
console.log('Offline annotation form: navigation, persistence and JSON export passed.');
