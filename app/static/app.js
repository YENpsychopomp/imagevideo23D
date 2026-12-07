// Upload page, job progress polling and routing (#/ and #/job/<id>). No framework.
import { openViewer, closeViewer } from './viewer.js';

const $ = (s) => document.querySelector(s);
const PHOTO = /\.(jpe?g|png|webp|heic|heif)$/i;
const VIDEO = /\.(mp4|mov|m4v)$/i;
const STEP_TITLES = ['抽幀', '3D 重建', '對齊', '格局辨識', '建模', '完成'];
const STAGE_INDEX = { frames: 0, recon: 1, align: 2, layout: 3, scene: 4, done: 5 };

let files = [];
let pollTimer = null;

// ------------------------------------------------------------ file picker ---
const input = $('#file-input');
const drop = $('#dropzone');

function kindOf(f) {
  if (VIDEO.test(f.name) || f.type.startsWith('video/')) return 'video';
  if (PHOTO.test(f.name) || f.type.startsWith('image/')) return 'photo';
  return null;
}
function fmtSize(n) {
  return n > 1e9 ? (n / 1e9).toFixed(1) + ' GB' : n > 1e6 ? (n / 1e6).toFixed(1) + ' MB' : Math.ceil(n / 1e3) + ' KB';
}
function addFiles(list) {
  const rejected = [];
  for (const f of list) {
    if (kindOf(f)) files.push(f); else rejected.push(f.name);
  }
  if (rejected.length) alert('不支援的檔案已略過：\n' + rejected.join('\n'));
  renderFiles();
}
function renderFiles() {
  const ul = $('#file-list');
  ul.innerHTML = '';
  files.forEach((f, i) => {
    const k = kindOf(f);
    const li = document.createElement('li');
    li.innerHTML = `<span class="ftype ${k}">${k === 'video' ? '影片' : '照片'}</span>
      <span class="fname"></span><span class="fsize">${fmtSize(f.size)}</span>
      <button class="fremove" title="移除" aria-label="移除">×</button>`;
    li.querySelector('.fname').textContent = f.name;
    li.querySelector('.fremove').onclick = () => { files.splice(i, 1); renderFiles(); };
    ul.appendChild(li);
  });
  const single = files.length === 1 && kindOf(files[0]) === 'photo';
  $('#single-hint').classList.toggle('hidden', !single);
  $('#btn-submit').disabled = files.length === 0;
  $('#btn-clear').disabled = files.length === 0;
}
input.addEventListener('change', () => { addFiles(input.files); input.value = ''; });
drop.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); input.click(); } });
['dragenter', 'dragover'].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add('drag'); }));
['dragleave', 'drop'].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove('drag'); }));
drop.addEventListener('drop', (e) => addFiles(e.dataTransfer.files));
$('#btn-clear').onclick = () => { files = []; renderFiles(); };

// ----------------------------------------------------------------- submit ---
$('#btn-submit').onclick = () => {
  if (!files.length) return;
  const fd = new FormData();
  files.forEach((f) => fd.append('files', f, f.name));
  $('#btn-submit').disabled = true;
  showProgressCard();
  setProgress({ title: '上傳中', pct: 0 });
  const xhr = new XMLHttpRequest();
  xhr.open('POST', '/api/jobs');
  xhr.upload.onprogress = (e) => {
    if (e.lengthComputable) setProgress({ title: `上傳中 ${fmtSize(e.loaded)} / ${fmtSize(e.total)}`, pct: 0, upload: e.loaded / e.total });
  };
  xhr.onload = () => {
    let res = {};
    try { res = JSON.parse(xhr.responseText); } catch { /* ignore */ }
    if (xhr.status !== 200) {
      showError(res.error || `上傳失敗（HTTP ${xhr.status}）`);
      $('#btn-submit').disabled = false;
      return;
    }
    files = []; renderFiles();
    location.hash = `#/job/${res.job_id}`;
  };
  xhr.onerror = () => { showError('上傳失敗：無法連線到伺服器'); $('#btn-submit').disabled = false; };
  xhr.send(fd);
};

// --------------------------------------------------------------- progress ---
function showProgressCard() {
  $('#progress-card').classList.remove('hidden');
  $('#job-error').classList.add('hidden');
  $('#job-warnings').classList.add('hidden');
  $('#btn-open').classList.add('hidden');
  $('#btn-log').classList.add('hidden');
  const ol = $('#steps');
  ol.innerHTML = STEP_TITLES.map((t) => `<li>${t}</li>`).join('');
}
function setProgress({ title, pct, upload, stageIdx = -1, failed = false }) {
  $('#progress-title').textContent = title;
  const p = upload !== undefined ? Math.round(upload * 100) : pct;
  $('#progress-pct').textContent = `${p}%`;
  $('#bar-fill').style.width = `${p}%`;
  [...$('#steps').children].forEach((li, i) => {
    li.className = i < stageIdx ? 'done' : i === stageIdx ? (failed ? 'failed' : (i === 5 ? 'done' : 'active')) : '';
  });
}
function showWarnings(el, warnings) {
  if (!warnings || !warnings.length) { el.classList.add('hidden'); return; }
  el.innerHTML = '<strong>注意</strong><ul></ul>';
  const ul = el.querySelector('ul');
  warnings.forEach((w) => { const li = document.createElement('li'); li.textContent = w.message; ul.appendChild(li); });
  el.classList.remove('hidden');
}
function showError(msg) {
  const el = $('#job-error');
  el.innerHTML = '<strong>處理失敗</strong><span></span>';
  el.querySelector('span').textContent = msg;
  el.classList.remove('hidden');
}

async function pollJob(id) {
  clearTimeout(pollTimer);
  let st;
  try {
    const r = await fetch(`/api/jobs/${id}`);
    st = await r.json();
    if (!r.ok) throw new Error(st.error || r.status);
  } catch (e) {
    showError(`無法取得進度：${e.message}`);
    return;
  }
  const idx = st.state === 'done' ? 5 : (STAGE_INDEX[st.stage] ?? 0);
  const title = st.state === 'queued' ? (st.stage_title || '排隊中')
    : st.state === 'done' ? '完成' : st.state === 'error' ? '處理失敗' : `${STEP_TITLES[idx]}中…`;
  setProgress({ title, pct: st.progress || 0, stageIdx: idx, failed: st.state === 'error' });
  showWarnings($('#job-warnings'), st.warnings);
  const log = $('#btn-log');
  log.href = `/runs/${id}/log.txt`;
  if (st.state === 'error') {
    showError(st.error || '未知錯誤');
    log.classList.remove('hidden');
    return;
  }
  if (st.state === 'done') {
    const open = $('#btn-open');
    open.href = `#/view/${id}`;
    open.classList.remove('hidden');
    log.classList.remove('hidden');
    loadJobList();
    return;
  }
  pollTimer = setTimeout(() => pollJob(id), 2000);  // poll every 2 s
}

// --------------------------------------------------------------- job list ---
async function loadJobList() {
  const ul = $('#job-list');
  try {
    const jobs = await (await fetch('/api/jobs')).json();
    if (!jobs.length) { ul.innerHTML = '<li class="muted">還沒有完成的模型</li>'; return; }
    ul.innerHTML = '';
    for (const j of jobs) {
      const li = document.createElement('li');
      const when = new Date((j.finished || j.mtime) * 1000).toLocaleString('zh-TW', { hour12: false });
      li.innerHTML = `<a href="#/view/${encodeURIComponent(j.job_id)}"><span class="jid"></span>
        <span class="meta">${j.rooms} 個空間${j.warnings ? ` · ${j.warnings} 則提醒` : ''} · ${when}</span></a>`;
      li.querySelector('.jid').textContent = j.job_id;
      ul.appendChild(li);
    }
  } catch {
    ul.innerHTML = '<li class="muted">無法讀取列表</li>';
  }
}

// ----------------------------------------------------------------- router ---
function route() {
  const h = location.hash;
  clearTimeout(pollTimer);
  let m;
  if ((m = h.match(/^#\/view\/([\w-]+)/))) {
    $('#view-upload').classList.add('hidden');
    $('#view-viewer').classList.remove('hidden');
    openViewer(m[1]);
    return;
  }
  closeViewer();
  $('#view-viewer').classList.add('hidden');
  $('#view-upload').classList.remove('hidden');
  if ((m = h.match(/^#\/job\/([\w-]+)/))) {
    showProgressCard();
    pollJob(m[1]);
  } else {
    $('#progress-card').classList.add('hidden');
  }
  loadJobList();
}
window.addEventListener('hashchange', route);
route();
