"use strict";

const CONTACT_PROTOCOL = "first-contact-descent-stop-15s-v2";
const READER_ID = /^rater0[1-4]$/;

function readerDraft(scope) {
  const namespace = ["runscope", CONTACT_PROTOCOL, scope].join(":");
  const item = id => namespace+":"+id;
  const active = namespace+":active";
  return {
    currentReader() {
      try { return sessionStorage.getItem(active)||""; }
      catch { return ""; }
    },
    setCurrentReader(id) {
      try { sessionStorage.setItem(active,id); }
      catch {}
    },
    read(id) {
      const content=localStorage.getItem(item(id));
      return content ? JSON.parse(content) : null;
    },
    write(id, data) {
      localStorage.setItem(item(id),JSON.stringify(data));
    },
  };
}

function downloadReaderCsv(filename, content) {
  const blob=new Blob([content],{type:"text/csv;charset=utf-8"});
  const url=URL.createObjectURL(blob);
  const link=document.createElement("a");
  link.href=url;
  link.download=filename;
  link.click();
  setTimeout(()=>URL.revokeObjectURL(url),1000);
}
