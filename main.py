import json, os, time, uuid
from typing import Literal, Optional
from fastapi import FastAPI, File, UploadFile, HTTPException
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

app = FastAPI(title="SkyGuard — HITL Drone Inspection Agent")
client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

# In-memory stores (swap for Redis/DB in production)
PENDING_APPROVALS = {}
TRACE_LOGS = {}

class PerceptionOutput(BaseModel):
    hazard_detected: bool
    hazard_type: str = Field(description="e.g., crack, fire, trespasser, obstacle, none")
    severity: Literal["LOW", "MEDIUM", "HIGH"]
    confidence: float = Field(ge=0.0, le=1.0)
    summary: str

class MissionDecision(BaseModel):
    recommended_action: Literal["CONTINUE", "HOVER_AND_REINSPECT", "RETURN_TO_HOME", "ALERT_OPERATOR"]
    reason: str
    requires_human_approval: bool

class ApprovalRequest(BaseModel):
    decision: Literal["APPROVE", "OVERRIDE_RTH"]
    operator_note: Optional[str] = ""

def tool_battery_check(battery_pct: int, distance_m: int) -> dict:
    # Simple deterministic tool execution (safety margin)
    required_pct = int(distance_m * 0.04) + 15
    return {"battery_pct": battery_pct, "required_for_rth": required_pct, "safe": battery_pct >= required_pct}

@app.post("/analyze")
async def analyze_frame(
    file: UploadFile = File(...),
    battery_pct: int = 62,
    distance_from_home_m: int = 400,
):
    run_id = str(uuid.uuid4())[:8]
    trace = []
    image_bytes = await file.read()

    # 1. Deterministic Tool Agent
    t0 = time.time()
    battery_info = tool_battery_check(battery_pct, distance_from_home_m)
    trace.append({
        "agent": "TelemetryTool",
        "latency_ms": round((time.time() - t0) * 1000, 1),
        "output": battery_info,
    })

    # 2. VLM Perception Agent (with safe fallback on failure)
    t1 = time.time()
    try:
        resp = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=[
                types.Part.from_bytes(data=image_bytes, mime_type=file.content_type or "image/jpeg"),
                "Analyze this aerial/industrial inspection image for safety hazards. Return strict JSON.",
            ],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=PerceptionOutput,
            ),
        )
        perception = PerceptionOutput.model_validate_json(resp.text)
    except Exception as e:
        trace.append({"agent": "PerceptionVLM", "error": str(e), "fallback": "RETURN_TO_HOME"})
        TRACE_LOGS[run_id] = trace
        return {"run_id": run_id, "status": "FALLBACK_TRIGGERED", "action": "RETURN_TO_HOME", "trace": trace}

    trace.append({
        "agent": "PerceptionVLM",
        "latency_ms": round((time.time() - t1) * 1000, 1),
        "output": perception.model_dump(),
    })

    # 3. Safety Gatekeeper / Decision Agent
    t2 = time.time()
    if not battery_info["safe"]:
        decision = MissionDecision(
            recommended_action="RETURN_TO_HOME",
            reason="Insufficient battery margin for continued flight.",
            requires_human_approval=False,
        )
    elif perception.hazard_detected and (perception.severity == "HIGH" or perception.confidence < 0.75):
        decision = MissionDecision(
            recommended_action="ALERT_OPERATOR",
            reason=f"High-severity or low-confidence ({perception.confidence}) hazard requires human sign-off.",
            requires_human_approval=True,
        )
    elif perception.hazard_detected:
        decision = MissionDecision(
            recommended_action="HOVER_AND_REINSPECT",
            reason=f"Moderate hazard ({perception.hazard_type}); gather closer frame.",
            requires_human_approval=False,
        )
    else:
        decision = MissionDecision(
            recommended_action="CONTINUE",
            reason="No hazards detected; telemetry nominal.",
            requires_human_approval=False,
        )

    trace.append({
        "agent": "SafetyGatekeeper",
        "latency_ms": round((time.time() - t2) * 1000, 1),
        "output": decision.model_dump(),
    })
    TRACE_LOGS[run_id] = trace

    if decision.requires_human_approval:
        PENDING_APPROVALS[run_id] = {"perception": perception.model_dump(), "decision": decision.model_dump()}

    return {
        "run_id": run_id,
        "status": "AWAITING_HUMAN_APPROVAL" if decision.requires_human_approval else "EXECUTED",
        "decision": decision.model_dump(),
        "trace": trace,
    }

@app.post("/approve/{run_id}")
async def human_approval(run_id: str, req: ApprovalRequest):
    if run_id not in PENDING_APPROVALS:
        raise HTTPException(status_code=404, detail="No pending approval for this run_id")
    item = PENDING_APPROVALS.pop(run_id)
    final_action = item["decision"]["recommended_action"] if req.decision == "APPROVE" else "RETURN_TO_HOME"
    TRACE_LOGS[run_id].append({"agent": "HumanOperator", "decision": req.decision, "note": req.operator_note, "final_action": final_action})
    return {"run_id": run_id, "final_action": final_action, "trace": TRACE_LOGS[run_id]}

@app.get("/traces/{run_id}")
async def get_trace(run_id: str):
    if run_id not in TRACE_LOGS:
        raise HTTPException(status_code=404, detail="Trace not found")
    return {"run_id": run_id, "trace": TRACE_LOGS[run_id]}
