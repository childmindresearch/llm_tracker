// Boot: a page with a project embedded opens on Code; the empty tool on Project.
{
  const embedded = loadEmbeddedProject();
  setProject(embedded);
  try { localStorage.setItem("ct-probe", "1"); localStorage.removeItem("ct-probe"); } catch (e) { $("#warn").hidden = false; }
  showTab(embedded ? "code" : "project");
  window.__ct = { app, TABS, showTab, setProject, loadEmbeddedProject, downloadProjectHTML, exportProjectJSON, importProjectJSON, makeAutosave,
    buildProject, coderStateToCSV, parseCoderCSV, code, adj };
}
