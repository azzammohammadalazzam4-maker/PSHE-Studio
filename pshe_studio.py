#!/usr/bin/env python3
"""PSHE Studio: localhost chat UI for supported Safetensors and GGUF models."""

import argparse
import gc
import json
import subprocess
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import psutil

from hardware_profiler import profile_hardware
from integrity_guard import IntegrityError, verify_integrity
from pshe_unified import resolve_model
from gguf_surgical_loader import GGUFSurgicalLoader
from real_model_adapter import SafetensorsAdapter
from stability_guardian import StabilityGuardian, StabilityLimitExceeded
from tree_cell_index import TreeCellIndex

try:
    from llama_cpp import Llama
except (ImportError, OSError) as exc:
    Llama = None
    LLAMA_BACKEND_ERROR = str(exc)
else:
    LLAMA_BACKEND_ERROR = None


HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>PSHE Studio</title>
<style>
:root{color-scheme:dark;--bg:#0b1020;--panel:#111a2e;--line:#25324a;--text:#e7edf7;--muted:#91a0b8;--accent:#65d6c4;--blue:#769bff}
*{box-sizing:border-box}body{margin:0;background:radial-gradient(ellipse at 70% 0,#182747 0,transparent 42%),var(--bg);color:var(--text);font:15px/1.5 Segoe UI,Arial,sans-serif;min-height:100vh}
.shell{max-width:1180px;margin:auto;padding:28px 24px;min-height:100vh;display:flex;flex-direction:column}.top{display:flex;align-items:center;justify-content:space-between;margin-bottom:24px}.brand{display:flex;gap:14px;align-items:center}.logo{height:44px;width:44px;border-radius:14px;background:linear-gradient(140deg,var(--accent),var(--blue));display:grid;place-items:center;color:#07111d;font-weight:900;font-size:19px}.title{font-size:20px;font-weight:750;letter-spacing:.2px}.byline{color:var(--muted);font-size:12px}.lang{background:#17233b;border:1px solid var(--line);color:var(--text);border-radius:10px;padding:8px 12px;cursor:pointer}
.setup{display:grid;grid-template-columns:1fr auto;gap:10px;background:var(--panel);border:1px solid var(--line);border-radius:16px;padding:16px;margin-bottom:18px}.setup label{grid-column:1/-1;color:var(--muted);font-size:12px}.setup input{min-width:0;background:#0b1325;border:1px solid var(--line);border-radius:9px;color:var(--text);padding:11px 12px}.btn{border:0;border-radius:10px;background:var(--accent);color:#07141a;padding:10px 16px;font-weight:700;cursor:pointer}.btn:disabled{opacity:.55;cursor:wait}.status{grid-column:1/-1;color:var(--muted);font-size:12px;min-height:18px}
.hardware{background:var(--panel);border:1px solid var(--line);border-radius:16px;padding:16px;margin-bottom:18px}.hardware-head{display:flex;justify-content:space-between;align-items:center;gap:12px;margin-bottom:12px}.hardware h3{margin:0;font-size:14px}.hardware-mode{color:var(--accent);font-size:12px}.hardware-grid{display:grid;grid-template-columns:1fr 1fr;gap:20px}.hardware-specs{color:var(--muted);font-size:12px;line-height:1.9}.hardware-control label{display:block;color:var(--muted);font-size:12px}.hardware-control input{width:100%;accent-color:var(--accent);margin:12px 0}.hardware-control output{font-variant-numeric:tabular-nums}.hardware-note{color:var(--muted);font-size:11px;margin:8px 0 0}.apply-ram{margin-top:8px}.turbo-toggle[aria-pressed=true]{background:#ffbf69;color:#241604}.turbo-warning{color:#ffcf8a;font-size:11px;margin:8px 0 0}
.main{flex:1;display:grid;grid-template-columns:minmax(0,1fr) 250px;gap:18px;min-height:460px}.chat,.telemetry{border:1px solid var(--line);border-radius:18px;background:rgba(17,26,46,.86);overflow:hidden}.chat{display:flex;flex-direction:column}.chat-head{padding:16px 18px;border-bottom:1px solid var(--line);font-weight:650}.messages{flex:1;overflow:auto;padding:20px;display:flex;flex-direction:column;gap:15px}.empty{margin:auto;color:var(--muted);text-align:center;max-width:400px}.msg{max-width:84%;padding:12px 15px;border-radius:15px;white-space:pre-wrap;overflow-wrap:anywhere}.user{align-self:flex-end;background:#203253}.assistant{align-self:flex-start;background:#172238;border:1px solid #293854}.composer{display:flex;gap:10px;padding:14px;border-top:1px solid var(--line)}textarea{flex:1;resize:vertical;min-height:48px;max-height:150px;background:#0b1325;color:var(--text);border:1px solid var(--line);border-radius:11px;padding:12px;font:inherit}.telemetry{padding:18px;height:max-content}.telemetry h3{margin:0 0 16px;font-size:14px}.metric{padding:12px 0;border-top:1px solid var(--line)}.metric small{display:block;color:var(--muted);font-size:11px}.metric strong{font-size:20px;font-variant-numeric:tabular-nums}.footer{text-align:center;color:#6d7b93;font-size:11px;padding:20px 4px 0}.busy{color:var(--accent)}
@media(max-width:800px){.main{grid-template-columns:1fr}.telemetry{display:grid;grid-template-columns:repeat(2,1fr);gap:10px}.telemetry h3{grid-column:1/-1;margin-bottom:0}.metric{padding:8px 0}.setup{grid-template-columns:1fr}.setup label,.status{grid-column:auto}.hardware-grid{grid-template-columns:1fr}.top{align-items:flex-start}}
</style></head>
<body><div class="shell">
<header class="top"><div class="brand"><div class="logo">P</div><div><div class="title">PSHE Studio</div><div class="byline">PSHE Studio — Founded &amp; Engineered by Mohammed Hussam Al-Azzam (محمد حسام العزام) &amp; Team</div></div></div><button class="lang" id="lang">العربية</button></header>
<section class="setup"><label id="pathLabel" for="modelPath">Local Safetensors or GGUF model folder, shard, or file</label><input id="modelPath" placeholder="C:\models\model.gguf or C:\models\bloom-560m"><button class="btn" id="initBtn">Initialize model</button><div class="status" id="status">Choose a local model to inspect and build its disk-backed tensor index.</div></section>
<section class="hardware"><div class="hardware-head"><h3 id="hardwareTitle">Device hardware profile</h3><span class="hardware-mode" id="hardwareMode">Detecting…</span></div><div class="hardware-grid"><div class="hardware-specs" id="hardwareSpecs">Loading hardware information…</div><div class="hardware-control"><label id="ramLimitLabel" for="ramLimit">Max RAM limit (GiB, advisory)</label><input id="ramLimit" type="range" min="0.25" max="8" step="0.25" value="1"><output id="ramLimitValue">1 GiB</output><div><button class="btn apply-ram" id="applyRam">Apply budget</button></div><p class="hardware-note" id="hardwareNote">This is a target for model context sizing, not an operating-system memory cap.</p></div></div></section>
<section class="hardware"><button class="btn turbo-toggle" id="turboToggle" type="button" aria-pressed="false">400B Turbo Sparse Mode: OFF</button><p class="turbo-warning" id="turboWarning">Experimental Safetensors mode: skips selected layers and prunes MLP columns; output may change.</p></section>
<main class="main"><section class="chat"><div class="chat-head" id="chatTitle">Chat</div><div class="messages" id="messages"><div class="empty" id="empty">Initialize a model, then ask a question. User prompts are cleared after each response.</div></div><div class="composer"><textarea id="prompt" placeholder="Message PSHE Studio..."></textarea><button class="btn" id="sendBtn">Send</button></div></section>
<aside class="telemetry"><h3 id="telemetryTitle">Live telemetry</h3><div class="metric"><small id="ramLabel">Peak RSS RAM</small><strong id="ram">—</strong></div><div class="metric"><small id="treeLabel">Tree lookup</small><strong id="tree">—</strong></div><div class="metric"><small id="speedLabel">Generation speed</small><strong id="speed">—</strong></div><div class="metric"><small id="formatLabel">Weight format</small><strong id="format">—</strong></div><div class="metric"><small id="paramLabel">Indexed parameters</small><strong id="params">—</strong></div><div class="metric"><small id="activeLabel">Active parameters</small><strong id="active">—</strong></div></aside></main>
<footer class="footer">PSHE Studio — Founded &amp; Engineered by Mohammed Hussam Al-Azzam (محمد حسام العزام) &amp; Team</footer></div>
<script>
const $=id=>document.getElementById(id);let ready=false,initialized=false,modelFormat="",history=[],arabic=false,turboMode=false,cooldownTimer=null,cooldownDeadline=0,sendInProgress=false;
const words={en:{path:"Local Safetensors or GGUF model folder, shard, or file",init:"Initialize model",chat:"Chat",telemetry:"Live telemetry",ram:"Peak RSS RAM",tree:"Tree lookup",speed:"Generation speed",format:"Weight format",params:"Indexed parameters",active:"Active parameters",notMeasured:"Not measured",send:"Send",placeholder:"Message PSHE Studio...",empty:"Initialize a model, then ask a question. Your messages stay in this browser session.",initial:"Choose a local model to inspect and build its disk-backed tensor index.",busy:"Working…",done:"Model indexed and ready.",ggufOnly:"GGUF metadata/dequantization is available; generation is not implemented.",unsupported:"Indexing is available, but inference is not enabled for this model.",need:"Initialize a model first.",error:"Error: "},ar:{path:"مجلد أو جزء أو ملف نموذج Safetensors أو GGUF",init:"تهيئة النموذج",chat:"المحادثة",telemetry:"قياسات مباشرة",ram:"أعلى RAM للعملية",tree:"زمن بحث الشجرة",speed:"سرعة التوليد",format:"صيغة الأوزان",params:"المعلمات المفهرسة",active:"المعلمات النشطة",notMeasured:"غير مقاسة",send:"إرسال",placeholder:"اكتب رسالتك إلى PSHE Studio...",empty:"هيّئ نموذجاً ثم اكتب سؤالك. تبقى المحادثة في جلسة المتصفح.",initial:"اختر نموذجاً محلياً لفهرسة أوزانه على القرص.",busy:"جارٍ التنفيذ…",done:"تمت فهرسة النموذج.",ggufOnly:"تتوفر قراءة بيانات GGUF وفك التكميم؛ توليد النص غير مطبّق.",unsupported:"الفهرسة متاحة، لكن الاستدلال غير مفعّل لهذا النموذج.",need:"هيّئ النموذج أولاً.",error:"خطأ: "}};
words.en.empty="Initialize a model, then ask a question. User prompts are cleared after each response.";
words.ar.empty="هيّئ نموذجاً ثم اكتب سؤالك. يُمسح السؤال بعد كل إجابة.";
const hardwareWords={en:{title:"Device hardware profile",ram:"Max RAM limit (GiB, advisory)",apply:"Apply budget",note:"Advisory target only; the OS does not enforce a hard process-memory cap.",total:"Total RAM",available:"Available RAM",safe:"Recommended safe budget",cores:"CPU cores",gpu:"GPU",backend:"llama.cpp GPU backend",yes:"available",no:"not available"},ar:{title:"مواصفات الجهاز",ram:"حد RAM الأقصى (GiB، استرشادي)",apply:"تطبيق الميزانية",note:"قيمة استرشادية فقط؛ لا يفرض النظام حداً صارماً لذاكرة العملية.",total:"إجمالي RAM",available:"RAM المتاحة",safe:"الميزانية الآمنة المقترحة",cores:"أنوية CPU",gpu:"GPU",backend:"دعم GPU في llama.cpp",yes:"متاح",no:"غير متاح"}};
hardwareWords.en.ram="Max extra process RAM (GiB)";
hardwareWords.en.note="Inference stops at 200 MiB available or sooner if the process budget is reached; safeguards are cooperative, not OS-enforced.";
hardwareWords.ar.ram="حد RAM الإضافي للعملية (GiB)";
hardwareWords.ar.note="يتوقف الاستدلال عند بقاء 200 MiB متاحة أو قبلها إذا بلغ حد العملية؛ الحماية تعاونية وليست حداً يفرضه النظام.";
const turboWords={en:{on:"400B Turbo Sparse Mode: ON",off:"400B Turbo Sparse Mode: OFF",warning:"Experimental Safetensors mode: skips selected layers and prunes MLP columns; output may change.",gguf:"Turbo Sparse Mode currently applies only to the Safetensors runner."},ar:{on:"وضع 400B Turbo Sparse: مفعّل",off:"وضع 400B Turbo Sparse: متوقف",warning:"وضع تجريبي لـSafetensors: يتخطى طبقات ويقلّص أعمدة MLP؛ قد تتغير الإجابة.",gguf:"وضع Turbo Sparse يعمل حالياً مع محرك Safetensors فقط."}};
function setLanguage(){const w=arabic?words.ar:words.en,h=hardwareWords[arabic?"ar":"en"];document.documentElement.lang=arabic?"ar":"en";document.documentElement.dir=arabic?"rtl":"ltr";$("pathLabel").textContent=w.path;$("initBtn").textContent=w.init;$("chatTitle").textContent=w.chat;$("telemetryTitle").textContent=w.telemetry;$("ramLabel").textContent=w.ram;$("treeLabel").textContent=w.tree;$("speedLabel").textContent=w.speed;$("formatLabel").textContent=w.format;$("paramLabel").textContent=w.params;$("activeLabel").textContent=w.active;$("hardwareTitle").textContent=h.title;$("ramLimitLabel").textContent=h.ram;$("applyRam").textContent=h.apply;$("hardwareNote").textContent=h.note;if($("active").dataset.measured!=="true")$("active").textContent=w.notMeasured;$("sendBtn").textContent=w.send;$("prompt").placeholder=w.placeholder;$("empty").textContent=w.empty;$("lang").textContent=arabic?"English":"العربية"}
function updateTurboButton(){const t=turboWords[arabic?"ar":"en"],button=$("turboToggle");button.textContent=turboMode?t.on:t.off;button.setAttribute("aria-pressed",turboMode?"true":"false");button.disabled=!ready||modelFormat==="GGUF";$("turboWarning").textContent=modelFormat==="GGUF"?t.gguf:t.warning}
$("lang").onclick=()=>{arabic=!arabic;setLanguage();updateTurboButton()};setLanguage();updateTurboButton();
async function get(url){const r=await fetch(url);const j=await r.json();if(!r.ok)throw Error(j.error||r.statusText);return j}
async function post(url,data){const r=await fetch(url,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(data)});const j=await r.json();if(!r.ok){const error=new Error(j.error||r.statusText);error.status=r.status;error.data=j;throw error}return j}
$("initBtn").onclick=async()=>{const p=$("modelPath").value.trim();if(!p){$("status").textContent=words[arabic?"ar":"en"].initial;return}const b=$("initBtn");b.disabled=true;$("status").innerHTML='<span class="busy">'+words[arabic?"ar":"en"].busy+'</span>';try{const r=await post("/api/initialize",{model_path:p});initialized=true;ready=!!r.inference_supported;modelFormat=r.model_format;$("format").textContent=r.weight_format||"—";$("params").textContent=r.parameter_count==null?"—":Number(r.parameter_count).toLocaleString();$("active").dataset.measured=r.active_parameters!=null?"true":"false";$("active").textContent=r.active_parameters==null?words[arabic?"ar":"en"].notMeasured:Number(r.active_parameters).toLocaleString();const w=words[arabic?"ar":"en"];const moe=r.is_moe?(arabic?" · نموذج MoE مكتشف":" · MoE model detected"):"";$("status").textContent=(ready?w.done:(r.note|| (modelFormat==="GGUF"?w.ggufOnly:w.unsupported)))+" ("+r.tensor_cells+" tensors, "+r.model_type+", "+r.weight_format+moe+")";$("messages").innerHTML='<div class="empty" id="empty">'+w.empty+'</div>';await loadHardware()}catch(e){initialized=false;ready=false;$("status").textContent=words[arabic?"ar":"en"].error+e.message}finally{b.disabled=false}};
async function loadHardware(){try{const p=await get("/api/hardware"),w=hardwareWords[arabic?"ar":"en"],statusWords=words[arabic?"ar":"en"];const mode=p.mode==="ultra-low"?(arabic?"ذاكرة منخفضة جداً":"Ultra-Low RAM Mode"):p.mode==="balanced"?(arabic?"متوازن":"Balanced Adaptive Mode"):(arabic?"أداء عالٍ":"High-Performance Mode");$("hardwareMode").textContent=mode;$("hardwareSpecs").textContent=`${w.total}: ${p.total_ram_gb} GiB · ${w.available}: ${p.available_ram_gb} GiB · ${w.safe}: ${p.safe_budget_gb} GiB · ${w.cores}: ${p.cpu_cores} · ${w.gpu}: ${p.gpu_name||w.no} · ${w.backend}: ${p.llama_gpu_backend?w.yes:w.no}`;const slider=$("ramLimit");slider.max=Math.max(.25,Math.ceil(p.total_ram_gb*4)/4);slider.value=Math.min(Number(slider.max),p.max_ram_limit_gb);$("ramLimitValue").textContent=Number(slider.value).toFixed(2)+" GiB";turboMode=!!p.turbo_sparse_mode;if(p.model_initialized){initialized=true;ready=!!p.inference_supported;modelFormat=p.model_format||"";$("format").textContent=p.weight_format||"—";$("params").textContent=p.parameter_count==null?"—":Number(p.parameter_count).toLocaleString();const moe=p.is_moe?(arabic?" · نموذج MoE مكتشف":" · MoE model detected"):"";$("status").textContent=(ready?statusWords.done:statusWords.unsupported)+" ("+(p.tensor_cells||0)+" tensors, "+(p.model_type||"unknown")+", "+(p.weight_format||"—")+moe+")"}updateTurboButton()}catch(e){$("hardwareSpecs").textContent=words[arabic?"ar":"en"].error+e.message}}
$("ramLimit").oninput=()=>{$("ramLimitValue").textContent=Number($("ramLimit").value).toFixed(2)+" GiB"};
$("applyRam").onclick=async()=>{try{const p=await post("/api/settings",{max_ram_limit_gb:Number($("ramLimit").value)});await loadHardware();$("status").textContent=(arabic?"تم تحديث الميزانية الاسترشادية.":"Advisory RAM budget updated.")+" "+p.hardware.max_ram_limit_gb+" GiB"}catch(e){$("status").textContent=words[arabic?"ar":"en"].error+e.message}};
 $("turboToggle").onclick=async()=>{try{const p=await post("/api/settings",{turbo_sparse_mode:!turboMode});turboMode=p.turbo_sparse_mode;updateTurboButton();$("status").textContent=turboMode?(arabic?"وضع تجريبي تقريبي مفعّل؛ قد تتغير النتائج.":"Approximate turbo mode enabled; output may change."):(arabic?"تم إيقاف الوضع التجريبي.":"Experimental mode disabled.")}catch(e){$("status").textContent=words[arabic?"ar":"en"].error+e.message}};
async function syncCooldown(){const state=await get("/api/stability");if(state.cooldown_remaining_seconds>0)startCooldown(state.cooldown_remaining_seconds)}
loadHardware();syncCooldown().catch(e=>{$("status").textContent=words[arabic?"ar":"en"].error+e.message});
function bubble(role,text){const empty=$("empty");if(empty)empty.remove();const d=document.createElement("div");d.className="msg "+role;d.textContent=text;$("messages").appendChild(d);$("messages").scrollTop=$("messages").scrollHeight;return d}
function refreshSendButton(){const remaining=Math.max(0,Math.ceil((cooldownDeadline-Date.now())/1000));if(sendInProgress){$("sendBtn").disabled=true;$("sendBtn").textContent=words[arabic?"ar":"en"].busy;return}if(remaining>0){$("sendBtn").disabled=true;$("sendBtn").textContent=(arabic?"جارٍ تبريد وتفريغ الخلايا... انتظر ":"Cooling and releasing memory... wait ")+remaining+"s";return}clearInterval(cooldownTimer);cooldownTimer=null;$("sendBtn").disabled=false;$("sendBtn").textContent=words[arabic?"ar":"en"].send}
function startCooldown(seconds=20){cooldownDeadline=Date.now()+Math.max(1,Number(seconds)||20)*1000;refreshSendButton();clearInterval(cooldownTimer);cooldownTimer=setInterval(refreshSendButton,250)}
$("sendBtn").onclick=async()=>{let text=$("prompt").value.trim();if(!text)return;const w=words[arabic?"ar":"en"];if(!initialized){$("status").textContent=w.need;return}if(!ready){$("status").textContent=modelFormat==="GGUF"?w.ggufOnly:w.unsupported;return}$("messages").innerHTML="";history.length=0;$("prompt").value="";history.push({role:"user",content:text});const userBubble=bubble("user",text);const wait=bubble("assistant",w.busy);text="";sendInProgress=true;refreshSendButton();try{const r=await post("/api/chat",{messages:history,max_new_tokens:64});wait.textContent=r.answer;history.length=0;userBubble.remove();$("ram").textContent=(r.telemetry.peak_rss_gb*1024).toFixed(0)+" MB";$("tree").textContent=r.telemetry.tree_lookup_us.toFixed(1)+" µs";$("speed").textContent=r.telemetry.tokens_per_second.toFixed(2)+" tok/s";$("format").textContent=r.telemetry.weight_format||"—";$("active").dataset.measured=r.telemetry.active_parameters!=null?"true":"false";$("active").textContent=r.telemetry.active_parameters==null?w.notMeasured:Number(r.telemetry.active_parameters).toLocaleString();startCooldown(r.cooldown_seconds||20)}catch(e){history.length=0;userBubble.remove();wait.textContent=w.error+e.message;if(e.status===429)startCooldown(e.data.remaining_seconds||20);else if(e.status>=500)startCooldown(20)}finally{sendInProgress=false;refreshSendButton()}};
$("prompt").addEventListener("keydown",e=>{if(e.key==="Enter"&&!e.shiftKey){e.preventDefault();$("sendBtn").click()}});
</script></body></html>"""


class StudioState:
    def __init__(self):
        self.lock = threading.RLock()
        self.inference_lock = threading.Lock()
        self.hardware = profile_hardware()
        self.guardian = StabilityGuardian(
            max(0.25, self.hardware["max_ram_limit_gb"])
        )
        self.cooldown_seconds = 20
        self.cooldown_until = 0.0
        self.chat_in_progress = False
        self.turbo_sparse_mode = False
        self.model_path = None
        self.model_dir = None
        self.checkpoint = None
        self.gguf_model_path = None
        self.gguf_context_length = None
        self.gguf_model = None
        self.index_path = None
        self.model_type = None
        self.model_format = None
        self.weight_format = None
        self.parameter_count = None
        self.is_moe = False
        self.moe_tensor_count = 0
        self.inference_supported = False
        self.tensor_cells = 0

    def try_begin_chat(self):
        with self.lock:
            now = time.monotonic()
            remaining = self.cooldown_until - now
            if self.chat_in_progress:
                return False, max(1, int(remaining + 0.999)), "inference_in_progress"
            if remaining > 0:
                return False, max(1, int(remaining + 0.999)), "cooldown"
            self.chat_in_progress = True
            return True, 0, None

    def finish_chat(self):
        with self.lock:
            self.chat_in_progress = False
            self.cooldown_until = time.monotonic() + self.cooldown_seconds

    def cooldown_remaining(self):
        with self.lock:
            return max(0.0, self.cooldown_until - time.monotonic())


CHAT_MAX_TOKENS = 64
INFERENCE_TIMEOUT_SECONDS = 300


STATE = StudioState()


def safetensors_summary(checkpoint: Path) -> tuple[str, int]:
    display_dtype = {
        "FLOAT16": "FP16",
        "BFLOAT16": "BF16",
        "FLOAT32": "FP32",
        "FLOAT64": "FP64",
        "INT8": "INT8",
    }
    if checkpoint.name.endswith(".safetensors.index.json"):
        index = json.loads(checkpoint.read_text(encoding="utf-8"))
        weight_map = index.get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError(f"invalid Safetensors index: {checkpoint}")
        files = sorted({(checkpoint.parent / name).resolve() for name in weight_map.values()})
    else:
        files = [checkpoint]

    dtypes = set()
    parameter_count = 0
    for file_path in files:
        adapter = SafetensorsAdapter(str(file_path))
        try:
            for tensor in adapter.tensors.values():
                dtype = tensor.dtype.upper()
                dtypes.add(display_dtype.get(dtype, dtype))
                count = 1
                for dimension in tensor.shape:
                    count *= dimension
                parameter_count += count
        finally:
            adapter.close()
    return "Safetensors " + "/".join(sorted(dtypes)), parameter_count


def safetensors_moe_info(checkpoint: Path) -> tuple[bool, int]:
    if checkpoint.name.endswith(".safetensors.index.json"):
        index = json.loads(checkpoint.read_text(encoding="utf-8"))
        weight_map = index.get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError(f"invalid Safetensors index: {checkpoint}")
        files = sorted({(checkpoint.parent / name).resolve() for name in weight_map.values()})
    else:
        files = [checkpoint]

    moe_tensor_count = 0
    for file_path in files:
        adapter = SafetensorsAdapter(str(file_path))
        try:
            moe_tensor_count += sum(
                1
                for tensor_name in adapter.tensors
                if any(marker in tensor_name.lower() for marker in (
                    "expert", "experts", "router", "gate_inp",
                    "gate_proj", "down_proj",
                ))
            )
        finally:
            adapter.close()
    return moe_tensor_count > 0, moe_tensor_count


def json_reply(handler, status, payload, headers=None):
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(body)))
    handler.send_header("Cache-Control", "no-store")
    for name, value in (headers or {}).items():
        handler.send_header(name, str(value))
    handler.end_headers()
    handler.wfile.write(body)


def scrub_chat_payload(data):
    if not isinstance(data, dict):
        return
    messages = data.get("messages")
    if isinstance(messages, list):
        for item in messages:
            if isinstance(item, dict):
                item.clear()
        messages.clear()
    data.clear()


def suppress_repeated_output(text: str) -> str:
    if not isinstance(text, str) or not text.strip():
        return text
    words = text.strip().split()
    collapsed = []
    index = 0
    while index < len(words):
        matched = False
        for period in range(min(8, (len(words) - index) // 2), 0, -1):
            unit = words[index:index + period]
            next_unit = words[index + period:index + 2 * period]
            if unit == next_unit:
                collapsed.extend(unit)
                index += period
                while (
                    index + period <= len(words)
                    and words[index:index + period] == unit
                ):
                    index += period
                matched = True
                break
        if not matched:
            collapsed.append(words[index])
            index += 1
    return " ".join(collapsed).strip()


def extract_assistant_answer(generated_text: str, prompt: str) -> str:
    if not isinstance(generated_text, str):
        return ""
    text = generated_text.strip()
    if isinstance(prompt, str) and prompt:
        if text.startswith(prompt):
            text = text[len(prompt):]
        elif prompt in text:
            before_marker, marker, after_marker = text.rpartition(prompt)
            if marker:
                text = after_marker
    for marker in ("\nassistant:", " assistant:", "Assistant:", "assistant:"):
        if marker in text:
            text = text.rsplit(marker, 1)[1]
            break
    text = suppress_repeated_output(text)
    return text.strip(" \t\r\n")


class StudioHandler(BaseHTTPRequestHandler):
    server_version = "PSHEStudio/1.0"

    def log_message(self, fmt, *args):
        return

    def do_GET(self):
        if self.path == "/" or self.path == "/index.html":
            body = HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/health":
            json_reply(self, 200, {"ok": True, "service": "PSHE Studio"})
        elif self.path == "/api/hardware":
            with STATE.lock:
                hardware = dict(STATE.hardware)
                hardware["turbo_sparse_mode"] = STATE.turbo_sparse_mode
                hardware["model_initialized"] = bool(STATE.model_path)
                hardware["model_format"] = STATE.model_format
                hardware["model_type"] = STATE.model_type
                hardware["weight_format"] = STATE.weight_format
                hardware["parameter_count"] = STATE.parameter_count
                hardware["tensor_cells"] = STATE.tensor_cells
                hardware["inference_supported"] = STATE.inference_supported
                hardware["is_moe"] = STATE.is_moe
                hardware["moe_tensor_count"] = STATE.moe_tensor_count
                json_reply(self, 200, hardware)
        elif self.path == "/api/stability":
            with STATE.lock:
                status = STATE.guardian.snapshot(
                    cooldown_remaining=max(0.0, STATE.cooldown_until - time.monotonic())
                )
                status["chat_in_progress"] = STATE.chat_in_progress
                status["cooldown_seconds"] = STATE.cooldown_seconds
                json_reply(self, 200, status)
        else:
            json_reply(self, 404, {"error": "Not found"})

    def do_POST(self):
        data = None
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length > 1024 * 1024:
                return json_reply(self, 413, {"error": "Request too large"})
            raw_body = bytearray(self.rfile.read(length))
            try:
                data = json.loads(raw_body.decode("utf-8"))
            finally:
                raw_body[:] = b"\0" * len(raw_body)
                del raw_body
            if self.path == "/api/initialize":
                return self.initialize(data)
            if self.path == "/api/chat":
                return self.chat(data)
            if self.path == "/api/settings":
                return self.update_settings(data)
            return json_reply(self, 404, {"error": "Not found"})
        except Exception as exc:
            status = 500 if self.path == "/api/chat" else 400
            return json_reply(self, status, {"error": str(exc)})
        finally:
            if self.path == "/api/chat":
                scrub_chat_payload(data)
                gc.collect()

    def update_settings(self, data):
        if not any(key in data for key in ("max_ram_limit_gb", "turbo_sparse_mode")):
            raise ValueError("provide a RAM limit or turbo_sparse_mode")
        with STATE.lock:
            hardware = dict(STATE.hardware)
            turbo_sparse_mode = STATE.turbo_sparse_mode
            model_format = STATE.model_format
            inference_supported = STATE.inference_supported
        if "max_ram_limit_gb" in data:
            hardware = profile_hardware(data["max_ram_limit_gb"])
        if "turbo_sparse_mode" in data:
            requested_mode = data["turbo_sparse_mode"]
            if not isinstance(requested_mode, bool):
                raise ValueError("turbo_sparse_mode must be a boolean")
            if requested_mode and (
                model_format != "Safetensors" or not inference_supported
            ):
                raise ValueError(
                    "Turbo Sparse Mode requires a supported Safetensors model"
                )
            turbo_sparse_mode = requested_mode
        with STATE.inference_lock:
            if "max_ram_limit_gb" in data and STATE.gguf_model is not None:
                STATE.gguf_model.close()
                STATE.gguf_model = None
        with STATE.lock:
            STATE.hardware = hardware
            STATE.turbo_sparse_mode = turbo_sparse_mode
            STATE.guardian.set_memory_budget(
                max(0.25, hardware["max_ram_limit_gb"])
            )
        return json_reply(self, 200, {
            "hardware": hardware,
            "turbo_sparse_mode": turbo_sparse_mode,
        })

    def initialize(self, data):
        model_path = Path(data.get("model_path", "")).expanduser().resolve()
        if model_path.is_dir():
            has_safetensors = (
                (model_path / "model.safetensors.index.json").exists()
                or any(model_path.glob("*.safetensors"))
            )
            has_gguf = any(model_path.glob("*.gguf"))
            if has_safetensors and has_gguf:
                raise ValueError(
                    "directory contains both Safetensors and GGUF; choose one file "
                    "or a format-specific model directory"
                )
        else:
            has_gguf = model_path.suffix.lower() == ".gguf"

        if has_gguf:
            with GGUFSurgicalLoader(model_path) as loader:
                model_dir = model_path if model_path.is_dir() else model_path.parent
                checkpoint = model_path
                gguf_model_path = loader.paths[0]
                gguf_context_length = loader.metadata.get("context_length")
                model_type = loader.architecture or "gguf"
                weight_format = loader.weight_format
                parameter_count = loader.parameter_count
                is_moe = loader.is_moe
                moe_tensor_count = loader.moe_tensor_count
            model_format = "GGUF"
            inference_supported = Llama is not None
        else:
            model_dir, checkpoint = resolve_model(model_path)
            gguf_model_path = None
            gguf_context_length = None
            config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
            model_type = config.get("model_type", "unknown")
            weight_format, parameter_count = safetensors_summary(checkpoint)
            model_format = "Safetensors"
            is_moe = bool(
                config.get("num_experts")
                or config.get("n_experts")
                or config.get("num_local_experts")
                or "moe" in str(model_type).lower()
            )
            if is_moe:
                detected_moe, moe_tensor_count = safetensors_moe_info(checkpoint)
                is_moe = is_moe or detected_moe
            else:
                moe_tensor_count = 0
            inference_supported = model_type in {
                "bloom", "llama", "qwen2", "qwen2_moe", "mistral"
            }

        index_path = Path(".pshe_studio_tree.sqlite").resolve()
        index = TreeCellIndex(str(index_path))
        try:
            count = index.index_model(str(model_path if has_gguf else checkpoint))
        finally:
            index.close()
        with STATE.inference_lock:
            if STATE.gguf_model is not None:
                STATE.gguf_model.close()
                STATE.gguf_model = None
            with STATE.lock:
                STATE.model_path = str(model_path)
                STATE.model_dir = str(model_dir)
                STATE.checkpoint = str(checkpoint)
                STATE.gguf_model_path = str(gguf_model_path) if gguf_model_path else None
                STATE.gguf_context_length = (
                    int(gguf_context_length) if gguf_context_length is not None else None
                )
                STATE.index_path = str(index_path)
                STATE.model_type = model_type
                STATE.model_format = model_format
                STATE.weight_format = weight_format
                STATE.parameter_count = parameter_count
                STATE.is_moe = is_moe
                STATE.moe_tensor_count = moe_tensor_count
                STATE.inference_supported = inference_supported
                STATE.tensor_cells = count
                if model_format == "GGUF" or not inference_supported:
                    STATE.turbo_sparse_mode = False
        return json_reply(self, 200, {
            "model_type": model_type,
            "tensor_cells": count,
            "model_format": model_format,
            "weight_format": weight_format,
            "parameter_count": parameter_count,
            "active_parameters": None,
            "is_moe": is_moe,
            "moe_tensor_count": moe_tensor_count,
            "active_parameters_note": (
                "MoE tensor routing detected, but active-expert execution is not instrumented."
                if is_moe
                else "Active parameter routing is not instrumented."
            ),
            "inference_supported": inference_supported,
            "turbo_sparse_mode": STATE.turbo_sparse_mode,
            "note": (
                "Install requirements-gguf.txt and restart Studio to enable GGUF generation."
                + (f" Backend load error: {LLAMA_BACKEND_ERROR}" if LLAMA_BACKEND_ERROR else "")
                if model_format == "GGUF" and Llama is None else None
            ),
        })

    def chat(self, data):
        messages = data.get("messages")
        if not isinstance(messages, list) or not messages:
            return json_reply(self, 400, {"error": "messages must be a non-empty list"})
        max_new_tokens = data.get("max_new_tokens", CHAT_MAX_TOKENS)
        if (
            isinstance(max_new_tokens, bool)
            or not isinstance(max_new_tokens, int)
            or not 1 <= max_new_tokens <= CHAT_MAX_TOKENS
        ):
            return json_reply(
                self, 400,
                {"error": f"max_new_tokens must be an integer from 1 to {CHAT_MAX_TOKENS}"},
            )
        with STATE.lock:
            model_path = STATE.model_path
            inference_supported = STATE.inference_supported
        if not model_path:
            return json_reply(self, 409, {"error": "Initialize a model first"})
        if not inference_supported:
            return json_reply(self, 501, {"error": "Inference is not enabled for this model"})
        try:
            STATE.guardian.check_memory()
        except StabilityLimitExceeded as exc:
            return json_reply(self, 503, {"error": str(exc)})

        acquired, remaining, reason = STATE.try_begin_chat()
        if not acquired:
            return json_reply(
                self,
                429,
                {
                    "error": (
                        "A response is still running; retry shortly."
                        if reason == "inference_in_progress"
                        else "Please wait for the 20-second cooldown to finish."
                    ),
                    "remaining_seconds": remaining,
                },
                headers={"Retry-After": remaining},
            )

        try:
            return self._chat_model(data, max_new_tokens)
        except StabilityLimitExceeded as exc:
            return json_reply(self, 503, {"error": str(exc)})
        except TimeoutError as exc:
            return json_reply(self, 504, {"error": str(exc)})
        finally:
            memory_cleanup = STATE.guardian.release_memory()
            STATE.finish_chat()
            self.memory_cleanup = memory_cleanup

    def _chat_model(self, data, max_new_tokens):
        messages = data.get("messages")
        if not isinstance(messages, list) or not messages:
            return json_reply(self, 400, {"error": "messages must be a non-empty list"})
        with STATE.lock:
            model_path = STATE.model_path
            model_dir = STATE.model_dir
            checkpoint = STATE.checkpoint
            index_path = STATE.index_path
            inference_supported = STATE.inference_supported
            model_format = STATE.model_format
            weight_format = STATE.weight_format
            model_type = STATE.model_type
            gguf_model_path = STATE.gguf_model_path
            gguf_context_length = STATE.gguf_context_length
            ram_limit_gb = STATE.hardware["max_ram_limit_gb"]
            turbo_sparse_mode = STATE.turbo_sparse_mode
        if not model_path:
            return json_reply(self, 409, {"error": "Initialize a model first"})
        if not inference_supported:
            details = (
                "Install requirements-gguf.txt and restart Studio to enable GGUF generation."
                if model_format == "GGUF"
                else f"Inference is not enabled for model type {model_type!r}."
            )
            return json_reply(self, 501, {"error": details})
        if model_format == "GGUF":
            return self.chat_gguf(
                messages,
                gguf_model_path,
                gguf_context_length,
                ram_limit_gb,
                weight_format,
                model_type,
                index_path,
                max_new_tokens,
            )
        prompt = "\n".join(
            f"{item.get('role', 'user')}: {item.get('content', '')}"
            for item in messages
        ) + "\nassistant:"
        prompt = prompt[-12000:]

        with STATE.inference_lock:
            report_path = Path(f".pshe_studio_{uuid.uuid4().hex}.json").resolve()
            command = [
                sys.executable,
                str(Path(__file__).with_name("run_pshe.py")),
                "--model_path", model_path,
                "--prompt", prompt,
                "--new-tokens", str(max_new_tokens),
                "--index-path", index_path,
                "--report-file", str(report_path),
                "--memory-budget-gb", str(ram_limit_gb),
                "--layer-timeout-seconds", "300",
                "--response-timeout-seconds", str(INFERENCE_TIMEOUT_SECONDS),
            ]
            if turbo_sparse_mode:
                command.append("--turbo-sparse")
            exact_report_path = report_path.with_name(
                report_path.stem + "_exact" + report_path.suffix
            )
            try:
                try:
                    completed = subprocess.run(
                        command,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.PIPE,
                        text=True,
                        encoding="utf-8",
                        timeout=INFERENCE_TIMEOUT_SECONDS + 10,
                    )
                except subprocess.TimeoutExpired as exc:
                    raise TimeoutError(
                        f"Inference exceeded the {INFERENCE_TIMEOUT_SECONDS}-second response watchdog."
                    ) from exc
                command.clear()
                if completed.returncode:
                    details = (completed.stderr or "")[-2000:]
                    return json_reply(self, 500, {"error": details or "Inference failed"})
                report = json.loads(report_path.read_text(encoding="utf-8"))
                completed = None
            finally:
                report_path.unlink(missing_ok=True)
                exact_report_path.unlink(missing_ok=True)
            inference = report["inference"]
            generated_text = inference["text"]
            answer = extract_assistant_answer(generated_text, prompt)
            telemetry = {
                "peak_rss_gb": inference["peak_rss_gb"],
                "tokens_per_second": inference["tokens_per_second"],
                "tree_lookup_us": report["tree_lookup_latency_us"],
                "weight_format": weight_format,
                "active_parameters": None,
                "turbo_sparse_mode": turbo_sparse_mode,
                "turbo_sparse": inference.get("turbo_sparse"),
            }
            report.clear()
            inference.clear()
            generated_text = ""
            prompt = ""
            return json_reply(self, 200, {
                "answer": answer,
                "cooldown_seconds": STATE.cooldown_seconds,
                "telemetry": telemetry,
                "model_type": model_type,
            })

    def chat_gguf(
        self,
        messages,
        model_path,
        context_length,
        ram_limit_gb,
        weight_format,
        model_type,
        index_path,
        max_new_tokens,
    ):
        if Llama is None or model_path is None:
            return json_reply(self, 501, {
                "error": "GGUF generation requires llama-cpp-python and a valid GGUF model."
            })
        conversation = []
        for item in messages[-12:]:
            if not isinstance(item, dict):
                continue
            role = item.get("role")
            content = item.get("content")
            if role in {"system", "user", "assistant"} and isinstance(content, str):
                conversation.append(f"{role.capitalize()}: {content}")
        if not conversation:
            return json_reply(self, 400, {"error": "No supported chat messages found"})

        prompt = "\n\n".join(conversation) + "\n\nAssistant:"
        model_context = context_length or 2048
        context_budget = max(128, int(ram_limit_gb * 512))
        n_ctx = max(128, min(int(model_context), context_budget))
        command = [
            sys.executable,
            str(Path(__file__).with_name("gguf_chat_worker.py")),
            "--model-path", model_path,
            "--context-length", str(n_ctx),
            "--new-tokens", str(max_new_tokens),
            "--memory-budget-gb", str(ram_limit_gb),
            "--layer-timeout-seconds", "300",
        ]
        try:
            completed = subprocess.run(
                command,
                input=json.dumps({"prompt": prompt[-12000:]}),
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=INFERENCE_TIMEOUT_SECONDS,
            )
        except subprocess.TimeoutExpired as exc:
            raise TimeoutError(
                f"GGUF inference exceeded the {INFERENCE_TIMEOUT_SECONDS}-second response watchdog."
            ) from exc
        if completed.returncode:
            details = (completed.stderr or "")[-2000:]
            return json_reply(self, 500, {"error": details or "GGUF inference failed"})
        result = json.loads(completed.stdout)
        answer = result["answer"]
        tokens_per_second = result["tokens_per_second"]
        peak_bytes = result["peak_rss_bytes"]
        result.clear()
        completed = None
        conversation.clear()
        prompt = ""

        with STATE.inference_lock:
            index = TreeCellIndex(index_path)
            try:
                leaf = index.first_leaf()
                if leaf is None:
                    raise RuntimeError("tree index contains no tensor leaf cells")
                _, lookup_us = index.timed_lookup(leaf["cell_id"], repeats=3)
            finally:
                index.close()

            return json_reply(self, 200, {
                "answer": answer,
                "cooldown_seconds": STATE.cooldown_seconds,
                "telemetry": {
                    "peak_rss_gb": peak_bytes / (1024**3),
                    "tokens_per_second": tokens_per_second,
                    "tree_lookup_us": lookup_us,
                    "weight_format": weight_format,
                    "active_parameters": None,
                },
                "model_type": model_type,
            })


def main():
    try:
        verify_integrity(Path(__file__).parent)
    except IntegrityError as exc:
        print(f"PSHE attribution protection: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
    parser = argparse.ArgumentParser(description="Run the PSHE Studio local chat UI")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if args.host not in ("127.0.0.1", "localhost"):
        raise ValueError("PSHE Studio only binds to localhost")
    STATE.guardian.apply_process_limits()
    server = ThreadingHTTPServer((args.host, args.port), StudioHandler)
    print(f"PSHE Studio listening at http://{args.host}:{args.port}/", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        with STATE.inference_lock:
            if STATE.gguf_model is not None:
                STATE.gguf_model.close()
                STATE.gguf_model = None


if __name__ == "__main__":
    main()
