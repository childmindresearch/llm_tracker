// The frame around the three tabs: which project is loaded, switching tabs,
// and writing the project into a copy of this page.

const app = { project: null, tab: null };
const TABS = {};  // name -> { show(): void }, registered by each tab module

function loadEmbeddedProject() {
  try { const p = JSON.parse($("#project").textContent); return p && p.schema === 1 ? p : null; } catch (e) { return null; }
}

function setProject(project) {
  app.project = project;
  $("#pname").textContent = project ? project.name : "";
}

function showTab(name) {
  app.tab = name;
  for (const b of document.querySelectorAll("#tabs button")) b.classList.toggle("on", b.dataset.tab === name);
  for (const s of document.querySelectorAll("section.tab")) s.hidden = s.id !== "tab-" + name;
  $("#hdr").innerHTML = "";
  if (TABS[name]) TABS[name].show();
}

const projectFileBase = project => `${slug(project.name)}_${project.projectId.slice(0, 6)}`;

function downloadProjectHTML(project) {
  const json = JSON.stringify(project).replace(/</g, "\\u003c").replace(/\u2028/g, "\\u2028").replace(/\u2029/g, "\\u2029");
  const re = /(<script id="project" type="application\/json">)[\s\S]*?(<\/script>)/;
  if (!re.test(pageSource)) throw new Error("This page has no project slot");
  downloadFile(projectFileBase(project) + ".html", pageSource.replace(re, (_, a, b) => a + json + b), "text/html");
}

function exportProjectJSON(project) {
  downloadFile(projectFileBase(project) + ".project.json", JSON.stringify(project, null, 2), "application/json");
}

async function importProjectJSON(file) {
  const p = JSON.parse(await readText(file));
  if (!p || p.schema !== 1 || !Array.isArray(p.docs) || !Array.isArray(p.codebook)) throw new Error("This is not a project file of this tool");
  return buildProject({ name: p.name, docs: p.docs, codebook: p.codebook, coders: p.coders || [], createdAt: p.createdAt, projectId: /^[0-9a-f]{16}$/.test(p.projectId) ? p.projectId : undefined });
}

$("#tabs").onclick = e => { const b = e.target.closest("button[data-tab]"); if (b) showTab(b.dataset.tab); };
$("#shellProjectFile").onchange = async e => {
  const f = e.target.files[0]; e.target.value = "";
  if (!f) return;
  try { setProject(await importProjectJSON(f)); app.loadedFromFile = true; toast(`Loaded ${app.project.docs.length} documents`); if (TABS[app.tab]) showTab(app.tab); }
  catch (err) { toast("Could not open the project: " + err.message, 6000); }
};
