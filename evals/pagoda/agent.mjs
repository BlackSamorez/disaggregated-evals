// The pinned Pi SDK owns the agent loop and its native read/write/edit/bash tools.
import fs from 'node:fs';
import path from 'node:path';
import { Type } from 'typebox';
import { createAgentSession, ModelRuntime, DefaultResourceLoader,
  SettingsManager, SessionManager } from '@earendil-works/pi-coding-agent';

const [runArg, gateway, promptFile, budgetArg, effort] = process.argv.slice(2);
const contextBudget = Number(budgetArg);
const run = path.resolve(runArg);
const work = path.join(run, 'work');
// The public working-directory prompt must be identical across configurations.
// Trials run sequentially; each artifact remains in its own evidence directory.
const cwd = path.resolve(import.meta.dirname, '.cache/agent-workspace');
const agentDir = path.join(run, '.pi');
fs.mkdirSync(work, {recursive: true});
fs.mkdirSync(agentDir, {recursive: true});
const log = event => fs.appendFileSync(path.join(run, 'agent.jsonl'), JSON.stringify({time: Date.now()/1000, ...event})+'\n');
async function post(route, body) {
  const response = await fetch(gateway + route, {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)});
  if (!response.ok) throw new Error(await response.text());
  return await response.json();
}
const runtime = await ModelRuntime.create({authPath:path.join(agentDir,'auth.json'),
  modelsPath:null, modelsStorePath:path.join(agentDir,'catalog.json'),
  allowModelNetwork:false, refreshOnCreate:false});
runtime.registerProvider('pagoda', {baseUrl:gateway+'/v1', api:'openai-completions', apiKey:'local',
  models:[{id:'Qwen3.8-27B', name:'Qwen3.8-27B', reasoning:true, input:['text','image'],
    cost:{input:0,output:0,cacheRead:0,cacheWrite:0}, contextWindow:contextBudget, maxTokens:32768,
    compat:{supportsStore:false, supportsDeveloperRole:false, supportsReasoningEffort:false,
      supportsUsageInStreaming:true, requiresReasoningContentOnAssistantMessages:true,
      requiresThinkingAsText:false, maxTokensField:'max_tokens'}}]});
await runtime.setRuntimeApiKey('pagoda','local');
const settings = SettingsManager.inMemory({compaction:{enabled:false}, retry:{enabled:false}});
settings.setHttpIdleTimeoutMs(0);
settings.setCacheWarmingMode('off');
const environment = `You are building a voxel pagoda in an initially empty working directory.
You have a hard ${contextBudget.toLocaleString('en-US')}-token FULL CONTEXT budget for this entire task, including instructions, tool outputs, screenshots, reasoning and generated code. This is not a per-response allowance. Tool results report remaining space. Work efficiently, create the artifact early and leave room to inspect screenshots and fix errors. The harness stops at the context limit, preserves your current artifact, and does not compact or restart.
Create the requested self-contained index.html here. Node.js is installed. You may use Three.js from a public CDN.
Use render_page to open index.html in real Chromium, inspect its screenshot and browser errors, and iterate on your design.
The browser viewport is 1280x720 with WebGL via SwiftShader. render_page returns a real image to you.
Inspect at least one screenshot before finishing. Do not use an external model or replace the task with a static image.
Canvas history is recorded automatically after each completed tool. Your final deliverable is index.html.`;
const loader = new DefaultResourceLoader({cwd, agentDir, settingsManager:settings,
  noExtensions:true,noSkills:true,noPromptTemplates:true,noThemes:true,noContextFiles:true,
  appendSystemPrompt:[environment], extensionFactories:[pi => {
    pi.on('tool_result', async event => {
      const captured = await post('/history/capture', {tool:event.toolName, call_id:event.toolCallId});
      return {content:[...event.content,{type:'text',text:[captured.budget,captured.capture_error].filter(Boolean).join('\n')}]};
    });
  }]});
await loader.reload();
const renderTool = {name:'render_page', label:'Render page',
  description:'Open the current index.html in Chromium. Return browser diagnostics and a real screenshot for visual inspection.',
  parameters:Type.Object({}),
  async execute() { return await post('/history/render', {}); }};
const {session} = await createAgentSession({cwd, agentDir, modelRuntime:runtime,
  model:runtime.getModel('pagoda','Qwen3.8-27B'), thinkingLevel:effort,
  tools:['read','write','edit','bash','render_page'],customTools:[renderTool],
  resourceLoader:loader,settingsManager:settings,
  sessionManager:SessionManager.create(cwd, path.join(run,'pi-sessions'))});
session.setAutoCompactionEnabled(false);
session.subscribe(event => {
  // Text deltas are already retained by native turns; avoid quadratic transcript logs.
  if (event.type !== 'message_update') log({event});
});
async function prompt(text,options) {
  await session.prompt(text,options);
  function check() {
    const last=session.messages.filter(m=>m.role==='assistant').at(-1);
    if (!last || ['error','aborted'].includes(last.stopReason)) throw new Error(last?.errorMessage || 'Agent did not finish');
  }
  check();
  while (session.messages.filter(m=>m.role==='assistant').at(-1)?.stopReason==='length') {
    await session.prompt('The previous response reached its per-response output limit. Continue the task within the remaining full-context budget. Inspect the current files and use complete new tool calls; do not assume a truncated tool call executed.');
    check();
  }
}
try {
  await prompt(fs.readFileSync(promptFile,'utf8'));
  // The same two review rounds run for every configuration. Some agents claim
  // to have rendered without calling a tool; actual images must reach the model.
  for (let review=1; review<=2; review++) {
    const rendered = await post('/history/render', {review});
    const images = rendered.content.filter(c => c.type==='image');
    const diagnostics = rendered.content.filter(c => c.type==='text').map(c=>c.text).join('\n');
    await prompt(`Mandatory screenshot review ${review}/2. This is the actual current browser capture and diagnostics, not a description of the intended scene. Inspect it carefully and improve index.html if needed. If there is no image, create the missing index.html and use render_page. Fix runtime errors and any missing, empty or visually weak scene.\n${diagnostics}`, {images});
  }
  const messages = session.messages;
  fs.writeFileSync(path.join(run,'pi-messages.json'), JSON.stringify(messages,null,2));
  const last = messages.filter(m=>m.role==='assistant').at(-1);
  if (!last || ['error','aborted'].includes(last.stopReason)) throw new Error(last?.errorMessage || 'Agent did not finish');
  log({event:{type:'evaluation_complete', stopReason:last.stopReason}});
} finally { session.dispose(); }
