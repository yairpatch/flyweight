// Every option of the engine in plain words: what it gives, what it costs and
// when to change it, grouped by what it is for. The engine itself says which
// options exist, their kinds and their defaults (/api/schema); one that is
// missing here still shows, in Other, under its flag and the engine's own help.
//
// One control can set several options that are really one choice, and says which
// it needs to be of any use, so that a page only shows what does something.
import type { ModelInfo, OptionSpec, Scalar, Values } from "./api";

export type Change = Record<string, string | number | boolean | undefined>;
type Need = "chats" | "several" | "guessing" | "cards" | "bf16" | "maker" | "folder" | "loops" | "window" | "experts" | "qwen4" | "halves";

export interface Control {
  id: string;
  /** The options it sets. */
  dests: string[];
  name: string;
  line: string;
  gives?: string;
  costs?: string;
  when?: string;
  /** What happens when nobody changes it. */
  normal: string;
  choices?: Array<[label: string, change: Change]>;
  /** A value of one's own, for one option. */
  own?: { dest: string; hint: string };
  /** An option that is only on or off. */
  flip?: string;
  rare?: boolean;
  needs?: Need;
}
export interface Part { title: string; warn?: string; controls: Control[] }
export interface Group { title: string; intro: string; parts: Part[] }
export interface Goal { title: string; intro: string; controls: string[]; tune?: boolean }

export const GROUPS: Group[] = [
  { title: "Memory", intro: "What it can keep in mind, and what that costs.", parts: [
   { title: "", controls: [
    { id: "ctx", dests: ["context_window"], name: "Conversation length",
      line: "How much text it can keep in mind at once, your messages and its replies together.",
      gives: "It can follow longer documents, chats and coding sessions. 32K is about 50 pages, 128K about 200.",
      costs: "Card memory. The more a conversation takes, the less is left for the model, which can slow replies.",
      when: "Raise it for long documents and coding tools. Leave it for everyday chat.",
      normal: "32K tokens",
      choices: [["32K", {}], ["128K", { context_window: 131072 }], ["256K", { context_window: 262144 }]],
      own: { dest: "context_window", hint: "Tokens, such as 65536" } },
    { id: "kv", dests: ["kv_dtype", "cache_type_k", "cache_type_v"], name: "Conversation packing",
      line: "How tightly the conversation is packed on the graphics card.",
      gives: "Half takes half the space and Quarter a quarter. The freed space goes to the model, which can make replies faster on a full card.",
      costs: "Small rounding, so answers can differ slightly.",
      when: "Try Half first when you use long conversations or the model barely fits.",
      normal: "Full (f16)",
      choices: [["Full", {}], ["Half", { kv_dtype: "q8_0" }], ["Quarter", { kv_dtype: "turbo4" }]],
      own: { dest: "kv_dtype", hint: "auto, f32, bf16 or turbo3" } },
    { id: "kvk", dests: ["cache_type_k"], name: "Packing, first half",
      line: "The keys of the conversation cache, packed on their own.",
      costs: "Small rounding, so answers can differ slightly.",
      when: "Conversation packing sets both halves together, which is right for nearly everyone.",
      normal: "Full (f16)",
      own: { dest: "cache_type_k", hint: "q8_0, turbo4" }, rare: true, needs: "halves" },
    { id: "kvv", dests: ["cache_type_v"], name: "Packing, second half",
      line: "The values of the conversation cache, packed on their own.",
      costs: "Small rounding, so answers can differ slightly.",
      when: "Conversation packing sets both halves together, which is right for nearly everyone.",
      normal: "Full (f16)",
      own: { dest: "cache_type_v", hint: "q8_0, turbo4" }, rare: true, needs: "halves" },
    { id: "cache", dests: ["prompt_cache_mib"], name: "Keep past chats ready",
      line: "Chats you switch away from stay in memory, so going back does not mean reading them again.",
      gives: "Returning to a long chat is quick.",
      costs: "Computer memory. Automatic uses an eighth of what is free, 8 GB at most.",
      when: "Turn it off only when you are short of memory.",
      normal: "Automatic",
      choices: [["Automatic", {}], ["Off", { prompt_cache_mib: "off" }]],
      own: { dest: "prompt_cache_mib", hint: "Size in MiB" } },
    { id: "cachedir", dests: ["prompt_cache_dir"], name: "Keep them after a restart",
      line: "Saves those chats to a folder when the model stops, and loads them when it starts.",
      gives: "Yesterday's long chat continues without reading it all again.",
      costs: "Disk space, and a slower stop and start.",
      when: "Useful for long coding sessions that go on for days.",
      normal: "Not saved",
      own: { dest: "prompt_cache_dir", hint: "Choose a folder" }, needs: "chats" },
    { id: "par", dests: ["parallel_sequences"], name: "Chats answered at once",
      line: "How many conversations can be answered at the same time.",
      gives: "Another app does not have to wait while the model answers you.",
      costs: "Card memory for each one, which leaves less for the model.",
      when: "Raise it when several apps or people share the model.",
      normal: "1",
      choices: [["1", {}], ["2", { parallel_sequences: 2 }], ["4", { parallel_sequences: 4 }]],
      own: { dest: "parallel_sequences", hint: "A number" }, rare: true },
    { id: "scratch", dests: ["scratch_context"], name: "Length of the extra chats",
      line: "Gives every chat after the first a shorter memory.",
      gives: "Saves card memory when the extra chats are small, such as titles and summaries.",
      costs: "Long prompts always go to the first chat.",
      when: "Only with 2 or more chats at once, and with guessing ahead off.",
      normal: "Same as the first",
      own: { dest: "scratch_context", hint: "Tokens, such as 8192" }, rare: true, needs: "several" },
   ] },
  ] },
  { title: "Speed", intro: "What works where, and how to get faster replies.", parts: [
   { title: "", controls: [
    { id: "draft", dests: ["mtp_drafts"], name: "Guess ahead",
      line: "Guesses the next few words and checks them all in one go.",
      gives: "Faster replies when the guesses are right. Wrong guesses are thrown away, so the answers are not less exact.",
      costs: "A little card memory. It pauses by itself where it does not help.",
      when: "Try 1 first, then 7 with a newer guessing file. It needs a model that comes with a guesser.",
      normal: "Off",
      choices: [["Off", {}], ["1", { mtp_drafts: 1 }], ["3", { mtp_drafts: 3 }], ["7", { mtp_drafts: 7 }]],
      own: { dest: "mtp_drafts", hint: "1 to 8" } },
    { id: "draftfile", dests: ["mtp_model"], name: "Guessing file",
      line: "A separate guesser, for a model without one or when a better one comes out.",
      gives: "Newer guessers are right more often, which means faster replies.",
      costs: "The file has to be made for this exact model.",
      when: "Leave it empty to use the one inside the model.",
      normal: "The model's own",
      own: { dest: "mtp_model", hint: "Choose a file" }, needs: "guessing" },
    { id: "room", dests: ["gpu_cache_mib"], name: "Share of the graphics card",
      line: "How much of the card the model may fill.",
      gives: "Leaving room keeps games, video and other apps smooth.",
      costs: "Slower replies, because more of the model waits in computer memory.",
      when: "Leave room when you use other heavy apps at the same time.",
      normal: "Full speed",
      choices: [["Leave room", { gpu_cache_mib: 7500 }], ["Full speed", {}]],
      own: { dest: "gpu_cache_mib", hint: "Size in MiB" } },
    { id: "backend", dests: ["backend"], name: "Where the model runs",
      line: "On the graphics card, or only on the processor.",
      gives: "Automatic uses the graphics card when there is one.",
      costs: "The processor alone is much slower.",
      when: "Choose Processor to keep the card completely free.",
      normal: "Automatic",
      choices: [["Automatic", {}], ["NVIDIA", { backend: "cuda" }], ["AMD", { backend: "rocm" }], ["Processor", { backend: "cpu" }]] },
    { id: "ngl", dests: ["gpu_layers"], name: "Layers on the card",
      line: "How many of the model's layers stay on the graphics card.",
      gives: "You decide the split yourself.",
      costs: "Too many and the model does not start. Too few and it is slow.",
      when: "Rarely. Automatic measures the free space for you.",
      normal: "Automatic",
      choices: [["Automatic", {}], ["All", { gpu_layers: "all" }]],
      own: { dest: "gpu_layers", hint: "20, or 1-10" }, rare: true },
    { id: "emode", dests: ["expert_mode"], name: "Where experts run",
      line: "This model is made of many small experts. This decides where they work.",
      gives: "Automatic keeps the busiest ones on the card and the rest in memory.",
      costs: "All on card starts only when every expert fits.",
      when: "Processor uses the least card memory. Otherwise leave it.",
      normal: "Automatic",
      choices: [["Automatic", {}], ["Processor", { expert_mode: "cpu" }], ["All on card", { expert_mode: "resident" }]], rare: true, needs: "experts" },
    { id: "threads", dests: ["cpu_threads"], name: "Processor threads",
      line: "How many processor cores help out.",
      gives: "Fewer threads leave more of the processor to other apps.",
      costs: "Usually slower replies.",
      when: "Lower it if the computer stutters while the model writes.",
      normal: "Automatic",
      choices: [["Automatic", {}]],
      own: { dest: "cpu_threads", hint: "A number" }, rare: true },
    { id: "device", dests: ["device"], name: "Which graphics card",
      line: "Picks the card when this computer has more than one.",
      gives: "You can keep one card for games and one for the model.",
      when: "Only matters with two or more cards.",
      normal: "The first",
      own: { dest: "device", hint: "0, 1, 2" }, rare: true, needs: "cards" },
    { id: "requant", dests: ["dense_requant"], name: "Shrink large layers",
      line: "Repacks very large 16-bit layers to 8 bits when loading.",
      gives: "Frees card memory.",
      costs: "Slightly less exact.",
      when: "Only for models saved in 16-bit (BF16).",
      normal: "Off",
      choices: [["Off", {}], ["Automatic", { dense_requant: "auto" }], ["Always", { dense_requant: "q8" }]], rare: true, needs: "bf16" },
   ] },
  ] },
  { title: "Answers", intro: "How it thinks, writes and stops.", parts: [
   { title: "Thinking", controls: [
    { id: "effort", dests: ["reasoning_effort"], name: "Thinking",
      line: "How much it thinks before it answers.",
      gives: "More thinking gives better answers to hard questions.",
      costs: "You wait longer for the answer.",
      when: "Low or Off for quick chat, High for math and code. Some models ignore the level, so use the limit below too.",
      normal: "The model decides",
      choices: [["Off", { reasoning_effort: "none" }], ["Low", { reasoning_effort: "low" }], ["High", { reasoning_effort: "high" }], ["Model decides", {}]],
      own: { dest: "reasoning_effort", hint: "medium or xhigh" } },
    { id: "budget", dests: ["thinking_budget"], name: "Thinking limit",
      line: "Stops the thinking after this many tokens and starts the answer.",
      gives: "It never thinks forever.",
      costs: "A hard question may be cut short.",
      when: "Set it when answers take too long to begin.",
      normal: "None in this chat, up to 2,048 for Claude Code",
      choices: [["None", {}], ["1,000", { thinking_budget: 1024 }], ["4,000", { thinking_budget: 4096 }]],
      own: { dest: "thinking_budget", hint: "Tokens" } },
   ] },
   { title: "Writing", controls: [
    { id: "temp", dests: ["temperature"], name: "Style",
      line: "Whether it sticks to the likeliest words or surprises you.",
      gives: "Precise is steadier. Creative is more varied.",
      costs: "Creative makes more mistakes.",
      when: "Precise for facts and code, Creative for stories and ideas.",
      normal: "The model's own setting",
      choices: [["Precise", { temperature: 0.3 }], ["Balanced", {}], ["Creative", { temperature: 1.1 }]],
      own: { dest: "temperature", hint: "0 to 2" } },
    { id: "max", dests: ["max_new_tokens"], name: "Longest reply",
      line: "Where a reply is cut off when an app does not say.",
      gives: "Room for long code and documents.",
      costs: "A reply that goes wrong runs longer.",
      when: "Raise it when answers stop in the middle.",
      normal: "4,096 tokens, about 3,000 words",
      choices: [["4,000", {}], ["8,000", { max_new_tokens: 8192 }], ["16,000", { max_new_tokens: 16384 }]],
      own: { dest: "max_new_tokens", hint: "Tokens" } },
    { id: "rep", dests: ["repetition_penalty"], name: "Repeating itself",
      line: "Makes words it just used less likely.",
      gives: "Breaks a model out of writing the same line again and again.",
      costs: "Copying text or code exactly gets harder.",
      when: "Only when you see it loop. This happens mostly with very small versions of a model.",
      normal: "Allow (1.0)",
      choices: [["Allow", {}], ["Discourage", { repetition_penalty: 1.1 }]],
      own: { dest: "repetition_penalty", hint: "1 to 2" } },
    { id: "topk", dests: ["top_k"], name: "Candidate words",
      line: "How many next words it chooses from.",
      gives: "Fewer is steadier, more is more varied.",
      when: "Rarely. Style does most of this.",
      normal: "The model's own, usually 40",
      own: { dest: "top_k", hint: "Automatic" }, rare: true },
    { id: "topp", dests: ["top_p"], name: "Likeliest share",
      line: "Chooses only from the likeliest words that add up to this share.",
      gives: "Lower is steadier.",
      when: "Rarely. Change Style first.",
      normal: "The model's own, usually 0.95",
      own: { dest: "top_p", hint: "Automatic" }, rare: true },
    { id: "minp", dests: ["min_p"], name: "Minimum chance",
      line: "Drops words that are far less likely than the best one.",
      gives: "Higher removes odd word choices.",
      when: "Raise it a little if Creative gets too strange.",
      normal: "The model's own, usually 0.05",
      own: { dest: "min_p", hint: "Automatic" }, rare: true },
    { id: "pres", dests: ["presence_penalty"], name: "Encourage new words",
      line: "Makes any word it already used a bit less likely.",
      gives: "Pushes it to new topics.",
      costs: "Too much and it avoids words it needs.",
      when: "For brainstorming.",
      normal: "Off (0)",
      own: { dest: "presence_penalty", hint: "-2 to 2" }, rare: true },
    { id: "freq", dests: ["frequency_penalty"], name: "Discourage frequent words",
      line: "Grows every time the same word is used.",
      gives: "Less of the same wording.",
      costs: "Too much and sentences get strange.",
      when: "When a favorite word keeps coming back.",
      normal: "Off (0)",
      own: { dest: "frequency_penalty", hint: "-2 to 2" }, rare: true },
    { id: "pwin", dests: ["penalty_window"], name: "How far back it checks",
      line: "How many recent tokens the three repetition options look at.",
      gives: "A longer look catches longer loops.",
      when: "Only together with one of those three.",
      normal: "64 tokens",
      own: { dest: "penalty_window", hint: "64" }, rare: true },
    { id: "tool", dests: ["max_tool_call_tokens"], name: "Longest tool call",
      line: "Ends a tool call that goes on longer than this.",
      gives: "Stops a coding tool that got stuck.",
      costs: "A big file written in one call can be cut off.",
      when: "Only if you see endless tool calls.",
      normal: "No limit",
      own: { dest: "max_tool_call_tokens", hint: "No limit" }, rare: true },
   ] },
  ] },
  { title: "Pictures", intro: "Looking at pictures and making them.", parts: [
   { title: "Looking at pictures", controls: [
    { id: "vision", dests: ["mmproj"], name: "Vision file",
      line: "Lets the model look at pictures you send.",
      gives: "Automatic uses the file that lies beside the model.",
      costs: "Some memory. On this model, computer memory instead of card memory.",
      when: "Choose the file yourself when it is in another folder.",
      normal: "Automatic",
      choices: [["Automatic", {}], ["Off", { _auto_mmproj: false }]],
      own: { dest: "mmproj", hint: "Choose a file" } },
    { id: "detail", dests: ["image_max_tokens"], name: "Picture detail",
      line: "How closely it looks at each picture.",
      gives: "High reads small text in screenshots and scans.",
      costs: "A detailed picture takes more of the conversation length, and longer to read.",
      when: "High for documents, Low for many photos.",
      normal: "1,024 tokens a picture",
      choices: [["Low", { image_max_tokens: 256 }], ["Normal", {}], ["High", { image_max_tokens: 4096 }]],
      own: { dest: "image_max_tokens", hint: "Tokens" } },
    { id: "urls", dests: ["image_urls"], name: "Pictures from links",
      line: "Which links it may open when an app sends a link instead of a picture.",
      gives: "Any also opens links on your own network.",
      costs: "With Any, an app could make it fetch pages inside your network.",
      when: "None if you never send links.",
      normal: "Public web only",
      choices: [["None", { image_urls: "deny" }], ["Public", {}], ["Any", { image_urls: "allow" }]], rare: true },
   ] },
   { title: "Making pictures", controls: [
    { id: "imodel", dests: ["image_model"], name: "Image maker",
      line: "Adds a second model that draws pictures.",
      gives: "Draw pictures from a description, here and in other apps.",
      costs: "A large download, and memory while it draws.",
      when: "Pick a Z-Image-Turbo or Qwen-Image-2.1 folder.",
      normal: "Off",
      own: { dest: "image_model", hint: "Choose a folder" } },
    { id: "iweights", dests: ["image_weights"], name: "Where the image maker waits",
      line: "On the graphics card, or in computer memory.",
      gives: "Memory leaves the card to the chat model.",
      costs: "A few more seconds a picture.",
      when: "Rarely. Automatic decides by size.",
      normal: "Automatic",
      choices: [["Automatic", {}], ["Card", { image_weights: "device" }], ["Memory", { image_weights: "host" }]], needs: "maker" },
    { id: "iprec", dests: ["image_precision"], name: "Picture quality",
      line: "How exact the math is while it draws.",
      gives: "Fast draws sooner.",
      costs: "Exact takes about eight times as long.",
      when: "Balanced is right for nearly everyone.",
      normal: "Balanced",
      choices: [["Fast", { image_precision: "fast" }], ["Balanced", {}], ["Exact", { image_precision: "exact" }]], needs: "maker" },
    { id: "isize", dests: ["image_max_size"], name: "Largest picture",
      line: "The longest side an app may ask for.",
      gives: "Bigger pictures.",
      costs: "More card memory for each picture.",
      when: "Rarely.",
      normal: "The image maker's own limit",
      own: { dest: "image_max_size", hint: "Pixels" }, rare: true, needs: "maker" },
    { id: "ireserve", dests: ["image_reserve"], name: "Set memory aside at the start",
      line: "Keeps room for the largest picture from the beginning.",
      gives: "A large picture never fails halfway for lack of memory.",
      costs: "The chat model has less room all the time.",
      when: "If large pictures fail.",
      normal: "Off",
      flip: "image_reserve", rare: true, needs: "maker" },
    { id: "itrans", dests: ["image_transformer"], name: "Replacement weights",
      line: "Uses another file for the image maker's main part.",
      gives: "A smaller version fits on a smaller card.",
      when: "When you downloaded such a file (GGUF).",
      normal: "The folder's own",
      own: { dest: "image_transformer", hint: "Choose a file" }, rare: true, needs: "maker" },
   ] },
  ] },
  { title: "Other apps", intro: "Using this model from other programs and devices.", parts: [
   { title: "", controls: [
    { id: "host", dests: ["host"], name: "Who can connect",
      line: "Only programs on this computer, or other devices too.",
      gives: "With My network, your phone or another computer can use this model.",
      costs: "Anyone on the network can use it, unless you set a password.",
      when: "Together with a password.",
      normal: "Only this computer",
      choices: [["This computer", {}], ["My network", { host: "0.0.0.0" }]],
      own: { dest: "host", hint: "An address" } },
    { id: "key", dests: ["api_key"], name: "Password",
      line: "Apps must send this to use the model. They usually call it an API key.",
      gives: "Keeps others out.",
      costs: "Every app you connect needs it.",
      when: "Always set one when other devices can connect.",
      normal: "None",
      own: { dest: "api_key", hint: "None" } },
    { id: "name", dests: ["model_name"], name: "Name for other apps",
      line: "What the model is called in the other app's list.",
      gives: "A short name is easier to type into settings.",
      when: "When an app expects a certain name.",
      normal: "The file's name",
      own: { dest: "model_name", hint: "Automatic" } },
    { id: "counter", dests: ["strip_total_tokens", "freeze_total_tokens"], name: "Claude Code's token counter",
      line: "Claude Code puts a changing number in the chat, which makes the model read everything again.",
      gives: "Each turn starts much sooner in long sessions.",
      costs: "The model no longer sees how many tokens are left.",
      when: "Choose Remove if you use Claude Code. Pin is the older way.",
      normal: "Leave it",
      choices: [["Leave it", {}], ["Remove", { strip_total_tokens: true }], ["Pin", { freeze_total_tokens: true }]] },
    { id: "port", dests: ["port"], name: "Port",
      line: "The number at the end of the address.",
      gives: "A fixed address for other apps.",
      when: "When another program already uses 8000. The app moves to a free one by itself.",
      normal: "8000",
      own: { dest: "port", hint: "8000" }, rare: true },
    { id: "cors", dests: ["cors_origin"], name: "Web pages that may connect",
      line: "Lets a web page from this address use the model.",
      gives: "Web apps can use your model.",
      costs: "That page can send anything to the model.",
      when: "Only for a web app you trust.",
      normal: "None",
      own: { dest: "cors_origin", hint: "https://app.example" }, rare: true },
    { id: "strict", dests: ["strict_model"], name: "Refuse other model names",
      line: "Turns away an app that asks for a different model.",
      gives: "You notice when an app is set up wrong.",
      costs: "Apps that send a made-up name stop working.",
      when: "Rarely.",
      normal: "Off",
      flip: "strict_model", rare: true },
    { id: "conc", dests: ["max_concurrent_requests"], name: "Requests at once",
      line: "More than this are told to try again later.",
      gives: "Protects the computer when many apps ask at once.",
      when: "Rarely.",
      normal: "64",
      own: { dest: "max_concurrent_requests", hint: "64" }, rare: true },
    { id: "conns", dests: ["max_connections"], name: "Open connections",
      line: "How many connections stay open together.",
      when: "Rarely.",
      normal: "128",
      own: { dest: "max_connections", hint: "128" }, rare: true },
    { id: "timeout", dests: ["request_timeout_seconds"], name: "Wait for a slow app",
      line: "How long an app may take to send its request.",
      when: "Raise it if large uploads are cut off.",
      normal: "30 seconds",
      own: { dest: "request_timeout_seconds", hint: "30" }, rare: true },
    { id: "alive", dests: ["sse_keepalive_seconds"], name: "Sign of life",
      line: "How often a waiting app hears that the model is still working.",
      gives: "Apps do not give up during a long read.",
      when: "Lower it if an app disconnects while it waits.",
      normal: "Every 10 seconds",
      own: { dest: "sse_keepalive_seconds", hint: "10" }, rare: true },
   ] },
  ] },
  { title: "Model file", intro: "Only for some kinds of files.", parts: [
   { title: "", controls: [
    { id: "ple", dests: ["ple"], name: "Word table",
      line: "Reads this model's word table from another file.",
      gives: "Use a table of another size, or one you keep elsewhere.",
      when: "When the model came without its table and there is none in its folder.",
      normal: "The model's own, or the one found in its folder",
      choices: [["Automatic", {}]],
      own: { dest: "ple", hint: "Choose a file" }, needs: "qwen4" },
    { id: "quant", dests: ["quant"], name: "Size after packing",
      line: "How small a model folder is packed the first time it opens.",
      gives: "Smaller is faster and needs less memory.",
      costs: "Smaller is also less exact.",
      when: "Take the largest that fits on your card.",
      normal: "Q6_K",
      choices: [["Q4", { quant: "Q4_K" }], ["Q6", {}], ["Q8", { quant: "Q8_0" }]],
      own: { dest: "quant", hint: "IQ4_XS, Q5_K, F32" }, needs: "folder" },
    { id: "imatrix", dests: ["imatrix"], name: "Packing guide",
      line: "A file that tells the packing which numbers matter most.",
      gives: "Small sizes lose less quality.",
      when: "Needed for the smallest size, IQ2_XS.",
      normal: "Used when it lies beside the model",
      own: { dest: "imatrix", hint: "Choose a file" }, needs: "folder" },
    { id: "loops", dests: ["loops"], name: "Loops",
      line: "How many times it goes over each word.",
      gives: "More loops give better answers.",
      costs: "Slower, and more memory.",
      when: "2 for everyday use.",
      normal: "The model's own",
      own: { dest: "loops", hint: "1 to 4" }, needs: "loops" },
   ] },
  ] },
  { title: "Experiments", intro: "The defaults are good, and Find the fastest settings tries several of these for you.", parts: [
   { title: "Faster, but less exact", warn: "These change what the model answers.", controls: [
    { id: "prior", dests: ["route_prior"], name: "Prefer experts already on the card",
      line: "Uses experts that are ready, even when others fit a little better.",
      gives: "About 15% faster with A little and 30% with More, measured on Qwen3.8 Flash-Next.",
      costs: "Answers change. More changes them more.",
      when: "Only when speed matters more than exact answers.",
      normal: "Off",
      choices: [["Off", {}], ["A little", { route_prior: 0.75 }], ["More", { route_prior: 1.5 }]], needs: "experts" },
    { id: "tail", dests: ["route_tail_skip"], name: "Skip the least important experts",
      line: "Leaves out low-ranked experts that are not on the card.",
      gives: "About 25% faster, measured on Qwen3.8 Flash-Next.",
      costs: "Answers change a little.",
      when: "Only when speed matters more than exact answers.",
      normal: "Off",
      choices: [["Off", {}], ["On", { route_tail_skip: 7 }]],
      own: { dest: "route_tail_skip", hint: "Rank" }, needs: "experts" },
   ] },
   { title: "Reading long prompts", controls: [
    { id: "rmoe", dests: ["routed_moe"], name: "Read long prompts on the card",
      line: "Sends experts through the card in batches while it reads.",
      gives: "Can read long prompts several times faster when the model does not fit on the card.",
      costs: "It sets several options below itself, and refuses to start if they disagree.",
      when: "For long documents and coding tools.",
      normal: "Off",
      flip: "routed_moe", needs: "experts" },
    { id: "hpre", dests: ["hybrid_prefill"], name: "Experts while reading",
      line: "Where experts work while it reads your prompt.",
      when: "Let Find the fastest settings choose.",
      normal: "Automatic",
      choices: [["Automatic", {}], ["Split", { hybrid_prefill: "split" }], ["Processor", { hybrid_prefill: "cpu" }]], rare: true, needs: "experts" },
    { id: "seed", dests: ["prefill_cache_seed"], name: "Keep experts from the prompt",
      line: "The experts your prompt used most stay on the card for the reply.",
      gives: "The reply starts at full speed.",
      when: "Let Find the fastest settings choose.",
      normal: "Automatic",
      choices: [["Automatic", {}], ["Off", { prefill_cache_seed: "off" }]],
      own: { dest: "prefill_cache_seed", hint: "Experts per layer" }, rare: true, needs: "experts" },
    { id: "ckpt", dests: ["prefill_checkpoint_interval"], name: "First save point",
      line: "How soon a long prompt is saved so that it can be reused.",
      gives: "A chat you edit in the middle continues from the last save point.",
      when: "Rarely.",
      normal: "After 256 tokens",
      own: { dest: "prefill_checkpoint_interval", hint: "256" }, rare: true },
    { id: "slots", dests: ["prefill_checkpoint_slots"], name: "Save points kept",
      line: "How many of them stay available.",
      gives: "More chances to reuse a prompt.",
      costs: "Memory for each.",
      when: "Rarely.",
      normal: "4",
      own: { dest: "prefill_checkpoint_slots", hint: "4" }, rare: true },
    { id: "swa", dests: ["swa_full"], name: "Keep everything in view",
      line: "Some models only look back a short way. This keeps the full history anyway.",
      gives: "Older prompts can be reused.",
      costs: "More card memory.",
      when: "Only for models with a sliding window.",
      normal: "Off",
      flip: "swa_full", rare: true, needs: "window" },
   ] },
   { title: "Moving experts", controls: [
    { id: "resid", dests: ["expert_residency"], name: "Swap experts while writing",
      line: "Brings experts to the card as the reply needs them.",
      gives: "No makes repeated runs behave the same.",
      costs: "No is slower.",
      when: "Only for tests that must repeat exactly.",
      normal: "Yes",
      choices: [["Yes", {}], ["No", { expert_residency: "immutable" }]], rare: true, needs: "experts" },
    { id: "paging", dests: ["expert_paging"], name: "How experts travel",
      line: "In steps through a buffer, or straight from memory.",
      gives: "Direct can be faster.",
      costs: "It locks the whole model in memory, which can slow other apps.",
      when: "Let Find the fastest settings choose.",
      normal: "Automatic",
      choices: [["Automatic", {}], ["Steps", { expert_paging: "staged" }], ["Direct", { expert_paging: "direct" }]], rare: true, needs: "experts" },
    { id: "warm", dests: ["cpu_prefetch_mib", "cpu_prefetch_auto"], name: "Load experts early",
      line: "Reads experts from disk before they are needed.",
      gives: "Fewer pauses when the model is larger than your memory.",
      costs: "Extra disk reading.",
      when: "When the model does not fit in memory.",
      normal: "Off",
      choices: [["Off", {}], ["Automatic", { cpu_prefetch_auto: true }]],
      own: { dest: "cpu_prefetch_mib", hint: "Size in MiB" }, rare: true, needs: "experts" },
    { id: "next", dests: ["next_layer_prefetch"], name: "Predict the next layer's experts",
      line: "Loads the experts that usually come next.",
      gives: "Fewer pauses when the model is larger than your memory.",
      costs: "Wrong predictions waste reading.",
      when: "Rarely.",
      normal: "Off (0)",
      own: { dest: "next_layer_prefetch", hint: "0 to 64" }, rare: true, needs: "experts" },
   ] },
  ] },
];

/** Things people want, and the few options that help with each. */
export const GOALS: Goal[] = [
  { title: "Get faster replies", intro: "These make the most difference. Find the fastest settings can also try them for you.", controls: ["draft", "draftfile", "kv", "room"], tune: true },
  { title: "Work with long documents or code", intro: "Give it more room, then pack the conversation tighter so that the model still fits.", controls: ["ctx", "kv", "cache", "rmoe"] },
  { title: "Leave room for games and other apps", intro: "Let the model use less of this computer.", controls: ["room", "threads", "ctx"] },
  { title: "Change how much it thinks", intro: "Less thinking answers sooner. More is better for hard questions.", controls: ["effort", "budget"] },
  { title: "Stop it repeating itself", intro: "Start with the first one. It is usually enough.", controls: ["rep", "temp", "pwin"] },
  { title: "Use it from another device", intro: "Open it to your network, and set a password.", controls: ["host", "key", "name"] },
  { title: "Show it pictures", intro: "It needs a vision file made for this model.", controls: ["vision", "detail"] },
  { title: "It does not fit or does not start", intro: "Make it need less memory, one step at a time.", controls: ["ctx", "kv", "room", "par"] },
];
export const OTHER = "Other";

export const CONTROLS: Control[] = GROUPS.flatMap((g) => g.parts.flatMap((p) => p.controls));
const BY_ID = new Map(CONTROLS.map((c) => [c.id, c]));
const BY_DEST = new Map(CONTROLS.flatMap((c) => c.dests.map((dest) => [dest, c] as const)).reverse());
export const controlOf = (id: string): Control => BY_ID.get(id)!;
/** The second option of a control that sets two different ones, for the tools that list them apart. */
const APART: Record<string, [name: string, line: string]> = {
  freeze_total_tokens: ["Pin Claude Code's token counter", "The older way. Removing it works better."],
  cpu_prefetch_auto: ["Load experts early by itself", "Chooses the size, and skips it when it is not needed."],
};

export function nameOf(spec: OptionSpec): string {
  const base = (spec.flag || spec.dest).replace(/^-+/, "").replace(/[-_]/g, " ");
  return APART[spec.dest]?.[0] ?? BY_DEST.get(spec.dest)?.name ?? base.charAt(0).toUpperCase() + base.slice(1);
}
export const helpOf = (spec: OptionSpec): string => APART[spec.dest]?.[1] ?? BY_DEST.get(spec.dest)?.line ?? spec.help;

/** A control for an option the engine has and this file does not know yet. */
export function unknown(spec: OptionSpec): Control {
  const base = { id: spec.dest, dests: [spec.dest], name: nameOf(spec), line: spec.help, normal: spec.default == null ? "Automatic" : String(spec.default) };
  return spec.kind === "bool" ? { ...base, flip: spec.dest } : { ...base, own: { dest: spec.dest, hint: spec.choices?.join(", ") ?? base.normal } };
}

// ---- What is set -------------------------------------------------------------

const isSet = (value: unknown): boolean => value !== undefined && value !== null && value !== "";

/** The options without those that only repeat what happens anyway, and with
 *  the two halves of the cache as one when they are the same. */
export function plain(values: Values, specs: Map<string, OptionSpec>): Values {
  const out: Values = {};
  for (const [dest, value] of Object.entries(values)) {
    const spec = specs.get(dest);
    if (isSet(value) && !(spec && isDefault(spec, value))) out[dest] = value;
  }
  if (out.expert_residency === "mutable") delete out.expert_residency;
  if (isSet(out.kv_dtype) || (isSet(out.cache_type_k) && out.cache_type_k === out.cache_type_v)) {
    out.kv_dtype = out.kv_dtype ?? out.cache_type_k; // the engine lets it decide over both
    delete out.cache_type_k;
    delete out.cache_type_v;
    if (out.kv_dtype === "f16") delete out.kv_dtype;
  }
  if (out._auto_mmproj !== false || isSet(out.mmproj)) delete out._auto_mmproj;
  return out;
}

/** Every option a control may set. */
const touches = (control: Control): string[] =>
  [...new Set([...control.dests, ...(control.choices ?? []).flatMap(([, change]) => Object.keys(change))])];
/** Whether a control has a value of its own; `set` is what plain() gives. */
export const isChanged = (control: Control, set: Values): boolean =>
  control.id === "kv" ? isSet(set.kv_dtype) : touches(control).some((dest) => isSet(set[dest]));

/** Which of a control's choices is on; -1 for a value of one's own. */
export function choiceOf(control: Control, set: Values): number {
  if (control.id === "kv" && (isSet(set.cache_type_k) || isSet(set.cache_type_v))) return -1; // each half on its own
  return (control.choices ?? []).findIndex(([, change]) => touches(control)
    .filter((dest) => control.id !== "kv" || dest === "kv_dtype")
    .every((dest) => (isSet(change[dest]) ? String(set[dest]) === String(change[dest]) : !isSet(set[dest]))));
}

/** The options after a control is set: its other options make room. */
export function put(control: Control, values: Values, change: Change): Values {
  const next = { ...values };
  for (const dest of touches(control)) delete next[dest];
  for (const [dest, value] of Object.entries(change)) {
    if (isSet(value)) next[dest] = value as Scalar;
    else delete next[dest];
  }
  return next;
}

/** A control's value in a few words. */
export function say(control: Control, set: Values): string {
  const at = choiceOf(control, set);
  if (control.id === "draft") return at === 0 ? "Off" : `Up to ${set.mtp_drafts} ${Number(set.mtp_drafts) === 1 ? "word" : "words"}`;
  if (at >= 0) return control.choices![at][0];
  if (control.flip) return set[control.flip] === false ? "Off" : "On";
  if (control.dests.includes("api_key")) return "Set";
  const value = String(set[control.own?.dest ?? ""] ?? control.dests.map((dest) => set[dest]).find(isSet) ?? "");
  const last = value.split(/[\\/]/).pop()!;
  return /^\d{4,}$/.test(value) ? Number(value).toLocaleString("en-US") : last || value;
}

// ---- What is of use here -------------------------------------------------------

/** What is known about the model and the computer; anything missing is unknown. */
export interface About {
  /** The model's experts share the graphics card with memory. */
  experts?: boolean;
  /** It can guess ahead without another file. */
  guesser?: boolean;
  cards?: number;
  info?: ModelInfo | null;
}

/** Why a control does nothing right now, or "" when it is worth showing. */
export function idle(control: Control, set: Values, about: About): string {
  if (!control.needs || isChanged(control, set)) return "";
  const { info } = about;
  const drafts = Number(set.mtp_drafts) || 0;
  switch (control.needs) {
    case "chats": return set.prompt_cache_mib === "off" || String(set.prompt_cache_mib) === "0" ? "Shows when Keep past chats ready is on." : "";
    case "several": return Number(set.parallel_sequences ?? 1) >= 2 && !drafts ? "" : "Shows with 2 or more chats at once and Guess ahead off.";
    case "guessing": return drafts || about.guesser === false ? "" : "Shows when Guess ahead is on.";
    case "maker": return isSet(set.image_model) ? "" : "Shows when you choose an image maker.";
    case "halves": return isSet(set.cache_type_k) || isSet(set.cache_type_v) ? "" : "Conversation packing sets this. Shows when a pasted command sets the two halves apart.";
    case "cards": return about.cards === 1 ? "This computer has one graphics card." : "";
    case "experts": return about.experts === false ? "Only for models made of experts that share the graphics card." : "";
    case "bf16": return info && !info.quant_mix.some((q) => q.type === "BF16") ? "Only for models saved in 16-bit." : "";
    case "folder": return info && info.format.toLowerCase() === "gguf" ? "Only for models that come as a folder. This one is a file." : "";
    case "loops": return info && info.architecture !== "dory2" ? "Only for Dory 2.0." : "";
    case "window": return info && !info.config.sliding_window ? "Only for models that look back a short way." : "";
    case "qwen4": return info && !/^qwen4/.test(info.architecture) ? "Only for Qwen4 models." : "";
  }
}

/** Whether a control is what a search asks for: its words, its flags or the engine's help. */
export function matches(control: Control, specs: Map<string, OptionSpec>, query: string): boolean {
  const needle = query.trim().toLowerCase();
  const { name, line, gives, when } = control;
  const own = control.dests.flatMap((dest) => [...(specs.get(dest)?.flags ?? []), specs.get(dest)?.help ?? ""]);
  return !needle || [name, line, gives, when, ...own].some((text) => text?.toLowerCase().includes(needle));
}

export function isDefault(spec: OptionSpec, value: Scalar | undefined): boolean {
  if (value === undefined || value === null || value === "") return true;
  if (spec.kind === "bool") return Boolean(value) === Boolean(spec.default ?? false);
  return String(value) === String(spec.default ?? "");
}

export function invalid(spec: OptionSpec, value: Scalar | undefined): string {
  if (isDefault(spec, value)) return "";
  if (spec.kind === "int" && !/^-?\d+$/.test(String(value).trim())) return "a whole number";
  if (spec.kind === "float" && !Number.isFinite(Number(value))) return "a number";
  return "";
}

const quote = (word: string): string => (/^[\w@%+=:,./\\-]+$/.test(word) ? word : `"${word.replace(/"/g, '\\"')}"`);

/** The command that starts the model with these options. */
export function commandFor(options: OptionSpec[], values: Values, model: string): string {
  const parts = ["flyweight", "serve", quote(model || "MODEL")];
  for (const spec of options) {
    const value = values[spec.dest];
    if (spec.positional || isDefault(spec, value ?? undefined)) continue;
    if (spec.kind === "bool") {
      if (Boolean(value) === (spec.store === "true")) parts.push(spec.flag);
    } else parts.push(spec.flag, spec.dest === "api_key" ? "YOUR_KEY" : quote(String(value)));
  }
  const extra = String(values._extra ?? "").trim();
  return extra ? `${parts.join(" ")} ${extra}` : parts.join(" ");
}
