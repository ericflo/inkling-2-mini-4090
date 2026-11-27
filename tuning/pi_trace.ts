// A benchmark-only Pi extension. Keep one copy of each message across a full repair.
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { createHash } from "node:crypto";
import { appendFileSync, linkSync, mkdirSync, unlinkSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { randomUUID } from "node:crypto";

export default function recordRepair(pi: ExtensionAPI) {
    const directory=process.env.INKLING_PI_TRACE_DIR;
    if (!directory) return;
    const objects=join(directory,"messages");
    mkdirSync(objects,{ recursive:true, mode:0o700 });
    const seen=new Set<string>();
    pi.on("before_provider_request", event => {
        const body=event.payload as Record<string,unknown>;
        if (!Array.isArray(body.messages) || body.model!=="inkling-2-mini") return;
        const ids=body.messages.map(message => {
            const json=JSON.stringify(message), id=createHash("sha256").update(json).digest("hex");
            if (!seen.has(id)) {
                const temp=join(objects,id+"."+randomUUID());
                writeFileSync(temp,json,{mode:0o600});
                try { linkSync(temp,join(objects,id)); }
                catch(error) { if ((error as NodeJS.ErrnoException).code!=="EEXIST") throw error; }
                finally { unlinkSync(temp); }
                seen.add(id);
            }
            return id;
        });
        const params:Record<string,unknown>={};
        for(const key of ["model","tools","tool_choice","temperature","top_p","max_tokens","max_completion_tokens","reasoning_effort","chat_template_kwargs","stop"]) {
            if (body[key]!==undefined) params[key]=body[key];
        }
        appendFileSync(join(directory,"requests.jsonl"),JSON.stringify({messages:ids,params})+"\n",{mode:0o600});
    });
}
