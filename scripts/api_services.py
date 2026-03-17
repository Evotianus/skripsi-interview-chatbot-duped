import asyncio
import json
from functools import wraps
from flask import Flask, request, jsonify
from flask_cors import CORS
from agent.coordinator import Coordinator
from agent.researcher import load_vectorstore, get_embedder
from utils.llm_provider import get_chat_model
import os
from dotenv import load_dotenv

load_dotenv()  # Load .env file

app = Flask(__name__)
cors = CORS(app) # allow CORS for all domains on all routes.
app.config['CORS_HEADERS'] = 'Content-Type'

os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'  # To avoid potential issues with certain libraries on macOS

# --- Token Auth ---
API_SECRET_TOKEN = os.environ.get("API_SECRET_TOKEN")
if not API_SECRET_TOKEN:
    raise RuntimeError("API_SECRET_TOKEN is not set. Add it to your .env file.")

def require_token(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        token = request.headers.get("X-API-Token")
        if not token or token != API_SECRET_TOKEN:
            return jsonify({"error": "Unauthorized"}), 401
        return f(*args, **kwargs)
    return decorated

# Global state for managing interview sessions
# In production, use proper session management (Redis, database, etc.)
sessions = {}
active_coordinator = None
active_embedder = None
active_vectordb = None
global_config = {
    "models_loaded": False
}

def initialize_models():
    """Initialize embeddings, vectorstore, and chat model once."""
    global active_embedder, active_vectordb, global_config
    if not global_config["models_loaded"]:
        try:
            active_embedder = get_embedder(fast=False)
            active_vectordb = load_vectorstore(fast=False)
            get_chat_model(temperature=0.2)  # Load chat model
            global_config["models_loaded"] = True
            return True
        except Exception as e:
            print(f"[ERROR] Failed to initialize models: {e}")
            return False
    return True

@app.route("/api/health", methods=["GET"])
def health_check():
    """Health check endpoint. No token required."""
    return jsonify({"status": "ok", "message": "API is running"}), 200

@app.route("/api/interview/start", methods=["POST"])
@require_token
def start_interview():
    """
    Start a new interview session.
    
    Request JSON:
    {
        "role": "Software Engineer",
        "level": "Junior|Mid|Senior",
        "n_questions": 5,
        "followup_enabled": true,
        "max_followups_per_question": 1
    }
    """
    global active_coordinator, active_embedder, active_vectordb
    
    try:
        if not initialize_models():
            return jsonify({"error": "Failed to initialize models"}), 500
        
        data = request.get_json() or {}
        role = data.get("role", "General")
        level = data.get("level", "Mid")
        n_questions = data.get("n_questions", 3)
        
        active_coordinator = Coordinator(role, level, n_questions)
        
        # Start interview asynchronously
        try:
            asyncio.run(active_coordinator.start_interview())
        except RuntimeError:
            # Event loop might already exist, use existing loop
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            loop.run_until_complete(active_coordinator.start_interview())
            loop.close()
        
        # Get first question
        if active_coordinator.current_q is not None and active_coordinator.conv:
            current_question = active_coordinator.conv[active_coordinator.current_q]
            return jsonify({
                "status": "success",
                "message": "Interview started",
                "role": role,
                "level": level,
                "n_questions": n_questions,
                "current_question_index": active_coordinator.current_q,
                "current_question": current_question.get("q"),
                "total_questions": n_questions,
            }), 200
        
        return jsonify({"error": "Failed to start interview"}), 500
        
    except Exception as e:
        print(f"[ERROR] start_interview: {e}")
        return jsonify({"error": str(e)}), 500

@app.route("/api/interview/submit-answer", methods=["POST"])
@require_token
def submit_answer():
    """
    Submit an answer to the current question and process it.
    
    Request JSON:
    {
        "answer": "The user's answer text",
        "followup_enabled": true,
        "max_followups_per_question": 1
    }
    
    Response: Conversation display with updated state
    """
    global active_coordinator
    
    try:
        if active_coordinator is None:
            return jsonify({"error": "No active interview session"}), 400
        
        data = request.get_json() or {}
        answer = data.get("answer", "").strip()
        followup_enabled = data.get("followup_enabled", True)
        max_followups_per_question = data.get("max_followups_per_question", 1)
        
        if not answer:
            return jsonify({"error": "Answer cannot be empty"}), 400
        
        # Process answer
        try:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            loop.run_until_complete(
                active_coordinator.answer_question(
                    answer,
                    followup_enabled=followup_enabled,
                    max_followups_per_question=max_followups_per_question,
                )
            )
            loop.close()
        except Exception as e:
            print(f"[ERROR] Failed to process answer: {e}")
            return jsonify({"error": f"Failed to process answer: {str(e)}"}), 500
        
        # Return conversation display data
        return get_conversation_display()
        
    except Exception as e:
        print(f"[ERROR] submit_answer: {e}")
        return jsonify({"error": str(e)}), 500

@app.route("/api/interview/status", methods=["GET"])
@require_token
def interview_status():
    """Get current interview status and conversation display."""
    global active_coordinator
    
    if active_coordinator is None:
        return jsonify({"error": "No active interview session"}), 400
    
    return get_conversation_display()

def get_conversation_display():
    """
    Build and return conversation display data.
    This is the processing of the Conversation Display function.
    """
    global active_coordinator
    
    try:
        if active_coordinator is None:
            return jsonify({"error": "No active interview session"}), 400
        
        # Build conversation history
        conversation = []
        for idx, turn in enumerate(active_coordinator.conv):
            conversation.append({
                "index": idx,
                "question": turn.get("q"),
                "answer": turn.get("a") or "(no answer yet)",
                "is_followup": turn.get("is_followup", False),
                "feedback": turn.get("feedback"),
                "question_number": f"Q{idx+1}" + (" (follow-up)" if turn.get("is_followup") else ""),
            })
        
        # Count main questions answered
        main_qs_answered = len(
            [t for t in active_coordinator.conv if t.get("a") and not t.get("is_followup")]
        )
        
        # Calculate progress
        progress = main_qs_answered / active_coordinator.n_questions if active_coordinator.n_questions > 0 else 0
        
        # Get current question info
        current_question_info = None
        if active_coordinator.current_q is not None:
            cur_idx = active_coordinator.current_q
            if 0 <= cur_idx < len(active_coordinator.conv):
                cur_turn = active_coordinator.conv[cur_idx]
                current_question_info = {
                    "index": cur_idx,
                    "question": cur_turn.get("q"),
                    "ready_for_answer": True,
                }
        
        # Build response
        response = {
            "status": "success",
            "interview_done": active_coordinator.done,
            "current_question_index": active_coordinator.current_q,
            "current_question": current_question_info,
            "conversation": conversation,
            "progress": {
                "main_questions_answered": main_qs_answered,
                "total_questions": active_coordinator.n_questions,
                "progress_percentage": round(progress * 100, 2),
            },
            "role": active_coordinator.role,
            "level": active_coordinator.level,
            "n_questions": active_coordinator.n_questions,
        }
        
        # If interview is done, add final feedback
        if active_coordinator.done:
            feedbacks = [t.get("feedback") for t in active_coordinator.conv if t.get("feedback")]
            transcript = "\n".join(
                [f"Q: {t['q']}\nA: {t['a']}" for t in active_coordinator.conv if t.get("a")]
            )
            response["interview_completed"] = {
                "transcript": transcript,
                "feedbacks": feedbacks,
            }
        
        return jsonify(response), 200
        
    except Exception as e:
        print(f"[ERROR] get_conversation_display: {e}")
        return jsonify({"error": str(e)}), 500

@app.route("/api/interview/reset", methods=["POST"])
@require_token
def reset_interview():
    """Reset the current interview session."""
    global active_coordinator
    
    try:
        active_coordinator = None
        return jsonify({
            "status": "success",
            "message": "Interview session reset",
        }), 200
    except Exception as e:
        print(f"[ERROR] reset_interview: {e}")
        return jsonify({"error": str(e)}), 500

@app.route("/", methods=["GET"])
def index():
    """Welcome endpoint. No token required."""
    return jsonify({
        "message": "Interview Agent API",
        "endpoints": {
            "health": "GET /api/health",
            "start_interview": "POST /api/interview/start",
            "submit_answer": "POST /api/interview/submit-answer",
            "interview_status": "GET /api/interview/status",
            "reset_interview": "POST /api/interview/reset",
        }
    }), 200

if __name__ == "__main__":
    import os
    port = int(os.environ.get("FLASK_RUN_PORT", 5001))
    print(f"Starting Flask app on 0.0.0.0:{port}")
    app.run(debug=True, host="0.0.0.0", port=port)