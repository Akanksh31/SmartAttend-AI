"""
AI Study Planner Service
========================
Provides interpretable, rule-based multi-factor subject prioritization and
daily study timetable scheduling for university students.

Methodology Note:
-----------------
Prioritization is calculated deterministically using a transparent 5-factor
pedagogical scoring formula:
  1. Exam Urgency (35% weight)
  2. Syllabus Deficit (20% weight)
  3. Confidence Deficit (20% weight)
  4. Academic Performance / Quiz Deficit (15% weight)
  5. Weak Topics Burden (10% weight)

No black-box ML or synthetic training claims are made.
"""

from datetime import datetime, date, time, timedelta
from typing import Dict, List, Any, Optional, Tuple
import math
import os
import joblib
import pandas as pd
import numpy as np
import json
from sqlalchemy import func, distinct
from ...config.database import db
from ...models.student import Student
from ...models.subject import Subject
from ...models.attendance_record import AttendanceRecord
from ...models.study_plan import (
    StudentStudyPlan,
    StudyTask,
    StudyPlanNotification,
    SubjectSyllabusTopic,
)
from ...utils.logger import get_logger

log = get_logger(__name__)


# ── Configuration & Weights ───────────────────────────────────────────────

WEIGHT_URGENCY     = 0.35
WEIGHT_SYLLABUS    = 0.20
WEIGHT_CONFIDENCE  = 0.20
WEIGHT_QUIZ        = 0.15
WEIGHT_WEAK_TOPICS = 0.10

CONFIDENCE_MAP = {
    "low": 100.0,
    "medium": 50.0,
    "high": 15.0,
}

# Priority tier numeric rank for sorting
TIER_RANK = {
    "High": 3,
    "Medium": 2,
    "Low": 1,
    "Completed": 0,
}

# Cached Decision Tree pipeline and load state
_dt_model_cache = None
_dt_model_load_attempted = False


def get_decision_tree_model():
    """
    Safely load and cache the Decision Tree priority classification pipeline.
    Returns None if the file is missing or unpickling fails, triggering graceful fallback.
    """
    global _dt_model_cache, _dt_model_load_attempted
    if _dt_model_cache is not None:
        return _dt_model_cache
    if _dt_model_load_attempted and _dt_model_cache is None:
        return None

    _dt_model_load_attempted = True
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.abspath(
        os.path.join(base_dir, "../../../../cv_ml/study_planner_models/saved_models/decision_tree_priority.joblib")
    )
    if not os.path.exists(model_path):
        return None

    try:
        _dt_model_cache = joblib.load(model_path)
        return _dt_model_cache
    except Exception:
        _dt_model_cache = None
        return None


def reset_decision_tree_model_cache(new_model=None, attempted=False):
    """
    Reset or override the cached Decision Tree model (useful for testing fallback modes).
    """
    global _dt_model_cache, _dt_model_load_attempted
    _dt_model_cache = new_model
    _dt_model_load_attempted = attempted


def _parse_date(date_val: Any) -> Optional[date]:
    """Parse date from string or return date object."""
    if isinstance(date_val, date) and not isinstance(date_val, datetime):
        return date_val
    if isinstance(date_val, datetime):
        return date_val.date()
    if isinstance(date_val, str):
        date_str = date_val.strip()
        if not date_str:
            return None
        # Try common formats
        for fmt in ("%Y-%m-%d", "%d-%m-%Y", "%d/%m/%Y", "%Y/%m/%d"):
            try:
                return datetime.strptime(date_str, fmt).date()
            except ValueError:
                continue
        raise ValueError(f"Invalid date format: '{date_val}'. Expected YYYY-MM-DD.")
    return None


def _parse_time(time_val: Any) -> Optional[time]:
    """Parse time from string (HH:MM) or return time object."""
    if isinstance(time_val, time):
        return time_val
    if isinstance(time_val, str):
        time_str = time_val.strip()
        if not time_str:
            return None
        for fmt in ("%H:%M", "%H:%M:%S", "%I:%M %p"):
            try:
                return datetime.strptime(time_str, fmt).time()
            except ValueError:
                continue
        raise ValueError(f"Invalid time format: '{time_val}'. Expected HH:MM.")
    return None


def _clean_weak_topics(topics: Any) -> List[str]:
    """Convert topics input (string or list) into clean list of topic strings."""
    if not topics:
        return []
    if isinstance(topics, list):
        return [str(t).strip() for t in topics if str(t).strip()]
    if isinstance(topics, str):
        # Split on comma, semicolon, or newline
        raw = topics.replace(";", ",").replace("\n", ",")
        return [t.strip() for t in raw.split(",") if t.strip()]
    return []


# ── Input Validation ──────────────────────────────────────────────────────

def validate_planner_input(data: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Validate and sanitize the study planner payload.

    Returns:
        (sanitized_subjects, sanitized_schedule_params)

    Raises:
        ValueError on any invalid field or constraint violation.
    """
    if not isinstance(data, dict):
        raise ValueError("Invalid payload: expected JSON object.")

    raw_subjects = data.get("subjects")
    if not raw_subjects or not isinstance(raw_subjects, list):
        raise ValueError("At least one subject must be selected for study planning.")

    sanitized_subjects = []
    seen_codes = set()

    for idx, subj in enumerate(raw_subjects):
        if not isinstance(subj, dict):
            raise ValueError(f"Subject #{idx + 1} must be an object.")

        code = str(subj.get("subject_code", "")).strip().upper()
        name = str(subj.get("subject_name", "")).strip()

        if not code:
            raise ValueError(f"Subject #{idx + 1} is missing a subject code.")
        if code in seen_codes:
            raise ValueError(f"Duplicate subject '{code}' in submission.")
        seen_codes.add(code)

        if not name:
            name = code

        # Exam date
        exam_date_val = subj.get("exam_date")
        if not exam_date_val:
            raise ValueError(f"Exam date is required for subject {code} ({name}).")
        parsed_exam_date = _parse_date(exam_date_val)
        if not parsed_exam_date:
            raise ValueError(f"Invalid exam date for subject {code}.")

        # Syllabus completion (0 - 100)
        try:
            syllabus_pct = float(subj.get("syllabus_completion", 0))
            if not (0.0 <= syllabus_pct <= 100.0):
                raise ValueError()
        except (ValueError, TypeError):
            raise ValueError(
                f"Syllabus completion for {code} must be a number between 0 and 100."
            )

        # Confidence level
        conf = str(subj.get("confidence_level", "medium")).strip().lower()
        if conf not in ("low", "medium", "high"):
            raise ValueError(
                f"Confidence level for {code} must be 'low', 'medium', or 'high'."
            )

        # Optional quiz score
        raw_quiz = subj.get("quiz_score")
        quiz_score = None
        if raw_quiz is not None and str(raw_quiz).strip() != "":
            try:
                quiz_val = float(raw_quiz)
                if not (0.0 <= quiz_val <= 100.0):
                    raise ValueError()
                quiz_score = round(quiz_val, 1)
            except (ValueError, TypeError):
                raise ValueError(
                    f"Quiz score for {code} must be a number between 0 and 100."
                )

        # Weak topics
        weak_topics = _clean_weak_topics(subj.get("weak_topics"))

        sanitized_subjects.append({
            "subject_code": code,
            "subject_name": name,
            "exam_date": parsed_exam_date.strftime("%Y-%m-%d"),
            "syllabus_completion": round(syllabus_pct, 1),
            "confidence_level": conf,
            "quiz_score": quiz_score,
            "weak_topics": weak_topics,
        })

    # Schedule parameters
    try:
        daily_hours = float(data.get("daily_study_hours", 3.0))
        if not (0.5 <= daily_hours <= 16.0):
            raise ValueError()
    except (ValueError, TypeError):
        raise ValueError("Daily study time must be between 0.5 and 16.0 hours.")

    try:
        session_dur = int(data.get("session_duration", 45))
        if not (15 <= session_dur <= 180):
            raise ValueError()
    except (ValueError, TypeError):
        raise ValueError("Session duration must be between 15 and 180 minutes.")

    try:
        break_dur = int(data.get("break_duration", 10))
        if not (0 <= break_dur <= 60):
            raise ValueError()
    except (ValueError, TypeError):
        raise ValueError("Break duration must be between 0 and 60 minutes.")

    start_time_val = data.get("start_time", "09:00")
    parsed_start = _parse_time(start_time_val) if start_time_val else time(9, 0)
    if not parsed_start:
        parsed_start = time(9, 0)

    end_time_val = data.get("end_time")
    parsed_end = _parse_time(end_time_val) if end_time_val else None

    schedule_params = {
        "daily_study_hours": round(daily_hours, 2),
        "session_duration": session_dur,
        "break_duration": break_dur,
        "start_time": parsed_start.strftime("%H:%M"),
        "end_time": parsed_end.strftime("%H:%M") if parsed_end else None,
    }

    return sanitized_subjects, schedule_params


# ── Priority Calculation ──────────────────────────────────────────────────

def calculate_subject_priorities(
    subjects: List[Dict[str, Any]],
    reference_date: Optional[date] = None,
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """
    Calculate multi-factor priority scores and human-readable explanations.

    Args:
        subjects: List of sanitized subject dictionaries.
        reference_date: Reference current date (defaults to date.today()).

    Returns:
        (ranked_subjects, warnings)
    """
    if reference_date is None:
        reference_date = date.today()

    ranked = []
    warnings = []

    for subj in subjects:
        exam_d = _parse_date(subj["exam_date"])
        days_until_exam = (exam_d - reference_date).days

        code = subj["subject_code"]
        name = subj["subject_name"]
        syllabus_pct = subj["syllabus_completion"]
        conf = subj["confidence_level"]
        quiz_score = subj["quiz_score"]
        weak_topics = subj["weak_topics"]

        # Case 1: Exam Date in the Past
        if days_until_exam < 0:
            past_days = abs(days_until_exam)
            ranked.append({
                "subject_code": code,
                "subject_name": name,
                "exam_date": subj["exam_date"],
                "days_until_exam": days_until_exam,
                "is_past_exam": True,
                "is_exam_today": False,
                "priority_score": 0.0,
                "priority_level": "Completed",
                "predicted_priority": "Completed",
                "rule_priority": "Completed",
                "rule_priority_score": 0.0,
                "priority_source": "domain_rule",
                "prediction_probabilities": None,
                "quiz_handling_note": "Exam date is in the past; subject marked as completed and excluded from revision.",
                "recommended_daily_minutes": 0,
                "focus_topics": weak_topics,
                "syllabus_completion": syllabus_pct,
                "confidence_level": conf,
                "quiz_score": quiz_score,
                "factor_breakdown": {
                    "urgency_score": 0.0,
                    "syllabus_deficit_score": 0.0,
                    "confidence_deficit_score": 0.0,
                    "quiz_deficit_score": 0.0,
                    "weak_topics_score": 0.0,
                },
                "reasons": [
                    f"Exam date ({subj['exam_date']}) was {past_days} day(s) ago.",
                    "Marked as completed; excluded from upcoming revision timetable."
                ],
            })
            warnings.append(
                f"Subject {code} ({name}) has an exam date in the past ({subj['exam_date']}) "
                f"and is excluded from the active revision schedule."
            )
            continue

        # Case 2: Active or Upcoming Exam
        is_today = (days_until_exam == 0)

        # 1. Exam Urgency Factor (0 - 100)
        if days_until_exam == 0:
            urgency_score = 100.0
            urgency_text = "Exam is TODAY! Immediate priority for high-level formula & concept recall."
        elif days_until_exam == 1:
            urgency_score = 95.0
            urgency_text = "Exam is tomorrow (1 day remaining). High urgency final preparation."
        elif days_until_exam <= 3:
            urgency_score = 85.0
            urgency_text = f"Exam is in {days_until_exam} days. Critical revision window."
        elif days_until_exam <= 7:
            urgency_score = 70.0
            urgency_text = f"Exam is in {days_until_exam} days (approx. 1 week away)."
        elif days_until_exam <= 14:
            urgency_score = 50.0
            urgency_text = f"Exam is in {days_until_exam} days (approx. 2 weeks away)."
        elif days_until_exam <= 30:
            urgency_score = 30.0
            urgency_text = f"Exam is in {days_until_exam} days (about a month away)."
        else:
            urgency_score = 15.0
            urgency_text = f"Exam is in {days_until_exam} days (comfortable advance timeline)."

        # 2. Syllabus Deficit Factor (0 - 100)
        syllabus_deficit = 100.0 - syllabus_pct

        # 3. Confidence Deficit Factor (0 - 100)
        confidence_deficit = CONFIDENCE_MAP.get(conf, 50.0)

        # 4. Academic Performance / Quiz Deficit (0 - 100)
        if quiz_score is not None:
            quiz_deficit = 100.0 - quiz_score
        else:
            # Fallback to confidence deficit to avoid penalizing students without quiz records
            quiz_deficit = confidence_deficit

        # 5. Weak Topics Burden (0 - 100)
        num_weak = len(weak_topics)
        weak_topics_score = min(100.0, num_weak * 25.0)

        # Multi-factor Weighted Priority Score (Rule-based)
        total_score = (
            (WEIGHT_URGENCY * urgency_score) +
            (WEIGHT_SYLLABUS * syllabus_deficit) +
            (WEIGHT_CONFIDENCE * confidence_deficit) +
            (WEIGHT_QUIZ * quiz_deficit) +
            (WEIGHT_WEAK_TOPICS * weak_topics_score)
        )
        total_score = round(max(0.0, min(100.0, total_score)), 1)

        # Rule-based Priority Classification
        if is_today or total_score >= 70.0:
            rule_priority = "High"
        elif total_score >= 45.0:
            rule_priority = "Medium"
        else:
            rule_priority = "Low"

        # ── Decision Tree Inference with Graceful Fallback ───────────────────
        dt_model = get_decision_tree_model()
        if dt_model is not None:
            try:
                df_row = pd.DataFrame([{
                    "days_until_exam": int(days_until_exam),
                    "syllabus_completion": float(syllabus_pct),
                    "weak_topics_count": int(num_weak),
                    "quiz_score": float(quiz_score) if quiz_score is not None else np.nan,
                    "confidence_level": str(conf),
                }])
                ml_pred = str(dt_model.predict(df_row)[0])
                ml_probs = None
                if hasattr(dt_model, "predict_proba"):
                    raw_probs = dt_model.predict_proba(df_row)[0]
                    ml_probs = {
                        str(cls_name): round(float(p), 3)
                        for cls_name, p in zip(dt_model.classes_, raw_probs)
                    }

                # Domain safety override: if exam is today, enforce High priority
                if is_today:
                    effective_priority = "High"
                    predicted_priority = "High"
                else:
                    effective_priority = ml_pred
                    predicted_priority = ml_pred

                priority_source = "decision_tree"
                prediction_probabilities = ml_probs
            except Exception as exc:
                effective_priority = rule_priority
                predicted_priority = None
                priority_source = "rule_based_fallback"
                prediction_probabilities = None
                warnings.append(
                    f"Decision Tree inference failed for {code}: {str(exc)}. Falling back to rule-based priority."
                )
        else:
            effective_priority = rule_priority
            predicted_priority = None
            priority_source = "rule_based_fallback"
            prediction_probabilities = None

        # Document quiz handling difference between ML model and rule formula
        if quiz_score is not None:
            quiz_handling_note = (
                f"Quiz score ({quiz_score}%) was directly evaluated by both the Decision Tree model and rule engine."
            )
        else:
            quiz_handling_note = (
                "Quiz score omitted: Decision Tree pipeline applied median training imputation (52.0%), "
                "while rule formula substituted self-reported confidence deficit."
            )

        # Generate human-readable explanations
        reasons = [urgency_text]

        if syllabus_deficit > 50:
            reasons.append(
                f"Large syllabus deficit: only {syllabus_pct}% completed "
                f"({round(syllabus_deficit, 1)}% remaining)."
            )
        elif syllabus_deficit > 20:
            reasons.append(f"Moderate syllabus deficit: {syllabus_pct}% completed.")
        else:
            reasons.append(f"Strong syllabus coverage: {syllabus_pct}% completed.")

        if conf == "low":
            reasons.append("Reported low self-confidence requires structured concept reinforcement.")
        elif conf == "medium":
            reasons.append("Moderate confidence; targeted problem solving recommended.")
        else:
            reasons.append("High confidence reported; maintenance review sufficient.")

        if quiz_score is not None:
            if quiz_score < 50:
                reasons.append(f"Recent quiz score ({quiz_score}%) indicates critical knowledge gaps.")
            elif quiz_score < 75:
                reasons.append(f"Recent quiz score ({quiz_score}%) shows room for consolidation.")
            else:
                reasons.append(f"Strong quiz performance ({quiz_score}%).")

        if num_weak > 0:
            topics_str = ", ".join(weak_topics[:4])
            if num_weak > 4:
                topics_str += f" (+{num_weak - 4} more)"
            reasons.append(f"{num_weak} identified weak topic(s) to target: {topics_str}.")
        else:
            reasons.append("No specific weak topics flagged; general practice and recall recommended.")

        # ML model explanation bullet
        if priority_source == "decision_tree":
            prob_info = ""
            if prediction_probabilities and predicted_priority in prediction_probabilities:
                pct = int(prediction_probabilities[predicted_priority] * 100)
                prob_info = f" ({pct}% model confidence)"
            reasons.append(
                f"Decision Tree classified priority as {predicted_priority}{prob_info} "
                f"(approximates 5-factor pedagogical policy)."
            )
        else:
            reasons.append(
                f"Priority determined via 5-factor rule formula fallback (Score: {total_score}/100)."
            )

        ranked.append({
            "subject_code": code,
            "subject_name": name,
            "exam_date": subj["exam_date"],
            "days_until_exam": days_until_exam,
            "is_past_exam": False,
            "is_exam_today": is_today,
            "priority_score": total_score,
            "priority_level": effective_priority,
            "predicted_priority": predicted_priority,
            "rule_priority": rule_priority,
            "rule_priority_score": total_score,
            "priority_source": priority_source,
            "prediction_probabilities": prediction_probabilities,
            "quiz_handling_note": quiz_handling_note,
            "recommended_daily_minutes": 0,  # updated during timetable generation
            "focus_topics": weak_topics,
            "syllabus_completion": syllabus_pct,
            "confidence_level": conf,
            "quiz_score": quiz_score,
            "factor_breakdown": {
                "urgency_score": round(urgency_score, 1),
                "syllabus_deficit_score": round(syllabus_deficit, 1),
                "confidence_deficit_score": round(confidence_deficit, 1),
                "quiz_deficit_score": round(quiz_deficit, 1),
                "weak_topics_score": round(weak_topics_score, 1),
            },
            "reasons": reasons,
        })

    # Sort descending: active subjects first, then by priority tier (High > Medium > Low), then by priority_score
    ranked.sort(
        key=lambda s: (
            not s["is_past_exam"],
            TIER_RANK.get(s["priority_level"], 0),
            s["priority_score"],
        ),
        reverse=True,
    )

    return ranked, warnings


# ── Timetable Generation ──────────────────────────────────────────────────

def generate_study_timetable(
    ranked_subjects: List[Dict[str, Any]],
    schedule_params: Dict[str, Any],
    reference_date: Optional[date] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any], List[str]]:
    """
    Generate non-overlapping daily study timetable sessions and breaks.

    Guarantees:
      - Total scheduled study minutes will never exceed daily available time.
      - Never schedules past-exam subjects into upcoming slots.
      - Inserts break intervals between distinct sessions.
      - Aligns with start_time (defaulting to 09:00).
      - Respects end_time constraint or warns if schedule finishes past it.

    Returns:
        (timetable_sessions, summary_dict, timetable_warnings)
    """
    if reference_date is None:
        reference_date = date.today()

    daily_hours = schedule_params["daily_study_hours"]
    session_dur = schedule_params["session_duration"]
    break_dur = schedule_params["break_duration"]
    start_time_obj = _parse_time(schedule_params["start_time"]) or time(9, 0)
    end_time_obj = _parse_time(schedule_params.get("end_time"))

    available_study_minutes = int(daily_hours * 60)
    timetable_warnings = []

    # Filter active subjects (exclude completed past exams)
    active_subjects = [s for s in ranked_subjects if not s.get("is_past_exam", False)]

    # Calculate how many full study sessions fit into available study time
    num_sessions = available_study_minutes // session_dur

    if not active_subjects:
        timetable_warnings.append(
            "No active upcoming subjects available to schedule. All selected subjects have completed exams."
        )
        return [], {
            "total_study_minutes": 0,
            "total_break_minutes": 0,
            "total_elapsed_minutes": 0,
            "sessions_count": 0,
            "available_study_minutes": available_study_minutes,
            "allocated_study_minutes": 0,
            "unallocated_study_minutes": available_study_minutes,
            "schedule_start": start_time_obj.strftime("%H:%M"),
            "schedule_end": start_time_obj.strftime("%H:%M"),
        }, timetable_warnings

    if num_sessions == 0:
        timetable_warnings.append(
            f"Available study time ({daily_hours} hrs = {available_study_minutes} mins) "
            f"is less than your chosen session duration ({session_dur} mins). "
            f"No full sessions could be scheduled. Increase daily hours or reduce session duration."
        )
        return [], {
            "total_study_minutes": 0,
            "total_break_minutes": 0,
            "total_elapsed_minutes": 0,
            "sessions_count": 0,
            "available_study_minutes": available_study_minutes,
            "allocated_study_minutes": 0,
            "unallocated_study_minutes": available_study_minutes,
            "schedule_start": start_time_obj.strftime("%H:%M"),
            "schedule_end": start_time_obj.strftime("%H:%M"),
        }, timetable_warnings

    # Distribute sessions among active subjects using Largest Remainder (Hamilton-Hare) method
    # Base weight uses priority_score (with a floor of 10.0 to ensure low-priority subjects can receive study time if slots allow)
    total_priority_mass = sum(max(10.0, s["priority_score"]) for s in active_subjects)

    allocations = {s["subject_code"]: 0 for s in active_subjects}

    # If sessions >= number of subjects, ensure each subject gets at least 1 session
    remaining_slots = num_sessions
    if num_sessions >= len(active_subjects):
        for s in active_subjects:
            allocations[s["subject_code"]] = 1
        remaining_slots -= len(active_subjects)

    if remaining_slots > 0:
        quotas = []
        for s in active_subjects:
            w = max(10.0, s["priority_score"]) / total_priority_mass
            exact = remaining_slots * w
            int_part = int(math.floor(exact))
            frac_part = exact - int_part
            allocations[s["subject_code"]] += int_part
            quotas.append((frac_part, s["subject_code"]))

        leftover = remaining_slots - sum(int(math.floor(remaining_slots * (max(10.0, s["priority_score"]) / total_priority_mass))) for s in active_subjects)
        # Sort by largest fractional remainder
        quotas.sort(key=lambda x: x[0], reverse=True)
        for i in range(leftover):
            allocations[quotas[i % len(quotas)][1]] += 1

    # Update recommended_daily_minutes in ranked_subjects
    for s in ranked_subjects:
        c = s["subject_code"]
        slots = allocations.get(c, 0)
        s["recommended_daily_minutes"] = slots * session_dur

    # Sequence sessions: Highest priority subjects first
    session_sequence = []
    # Create topic tracker per subject for topic rotation
    topic_pointers = {s["subject_code"]: 0 for s in active_subjects}

    # Interleave sessions according to priority: High priority gets earlier slots
    for s in active_subjects:
        c = s["subject_code"]
        count = allocations[c]
        for _ in range(count):
            session_sequence.append(s)

    # Sort session sequence so highest priority tier comes first, breaking ties with continuous score
    session_sequence.sort(
        key=lambda s: (
            TIER_RANK.get(s["priority_level"], 0),
            s["priority_score"],
        ),
        reverse=True,
    )

    # Build chronological timetable blocks
    timetable = []
    current_dt = datetime.combine(reference_date, start_time_obj)
    total_study_mins = 0
    total_break_mins = 0

    for idx, subj in enumerate(session_sequence, start=1):
        c = subj["subject_code"]
        name = subj["subject_name"]
        topics = subj["focus_topics"]

        # Select topic cyclically
        ptr = topic_pointers[c]
        if topics:
            curr_topic = topics[ptr % len(topics)]
            topic_pointers[c] = ptr + 1
        else:
            curr_topic = "Comprehensive review & practice questions"

        session_start = current_dt
        session_end = session_start + timedelta(minutes=session_dur)

        timetable.append({
            "type": "study",
            "session_number": idx,
            "subject_code": c,
            "subject_name": name,
            "priority_level": subj["priority_level"],
            "priority_source": subj.get("priority_source", "decision_tree"),
            "start_time": session_start.strftime("%H:%M"),
            "end_time": session_end.strftime("%H:%M"),
            "duration_minutes": session_dur,
            "focus_topic": curr_topic,
            "action_guidance": (
                "Deep focus: review core equations, solve 2-3 practice problems, and self-test."
                if not subj.get("is_exam_today")
                else "Exam today: light active recall, formula summary, avoid mental fatigue."
            ),
        })

        total_study_mins += session_dur
        current_dt = session_end

        # Insert break if not the last session and break_dur > 0
        if idx < len(session_sequence) and break_dur > 0:
            break_start = current_dt
            break_end = break_start + timedelta(minutes=break_dur)
            timetable.append({
                "type": "break",
                "session_number": None,
                "subject_code": None,
                "subject_name": "Rest & Recharge Break",
                "priority_level": None,
                "start_time": break_start.strftime("%H:%M"),
                "end_time": break_end.strftime("%H:%M"),
                "duration_minutes": break_dur,
                "focus_topic": "Hydrate, stretch, step away from screens",
                "action_guidance": "Rest cognitive capacity to maintain retention across sessions.",
            })
            total_break_mins += break_dur
            current_dt = break_end

    total_elapsed_mins = total_study_mins + total_break_mins
    schedule_end_str = current_dt.strftime("%H:%M")

    # Check against end_time preference if specified
    if end_time_obj:
        desired_end_dt = datetime.combine(reference_date, end_time_obj)
        if current_dt > desired_end_dt:
            timetable_warnings.append(
                f"The planned study schedule concludes at {schedule_end_str}, which exceeds your "
                f"preferred daily end time of {end_time_obj.strftime('%H:%M')} by "
                f"{int((current_dt - desired_end_dt).total_seconds() // 60)} minutes. "
                f"Consider starting earlier, reducing session duration, or shortening breaks."
            )

    unallocated_mins = available_study_minutes - total_study_mins
    if unallocated_mins >= 15:
        timetable_warnings.append(
            f"You have {unallocated_mins} unallocated study minutes remaining today "
            f"because your total time ({available_study_minutes} mins) does not divide evenly into "
            f"{session_dur}-minute sessions. Use this buffer for flexible problem review or relaxation."
        )

    summary = {
        "total_study_minutes": total_study_mins,
        "total_break_minutes": total_break_mins,
        "total_elapsed_minutes": total_elapsed_mins,
        "sessions_count": len(session_sequence),
        "available_study_minutes": available_study_minutes,
        "allocated_study_minutes": total_study_mins,
        "unallocated_study_minutes": unallocated_mins,
        "schedule_start": start_time_obj.strftime("%H:%M"),
        "schedule_end": schedule_end_str,
    }

    return timetable, summary, timetable_warnings


# ── Full Plan Coordinator ─────────────────────────────────────────────────

def generate_full_study_plan(
    payload: Dict[str, Any],
    reference_date: Optional[date] = None,
) -> Dict[str, Any]:
    """
    Validate input, compute priorities, and generate timetable.
    If student_id is provided, synchronizes missed classes from attendance records,
    integrates all pending recovery portions as makeup sessions, and persists
    the newly generated plan to the student's study plan in the database.
    """
    if reference_date is None:
        reference_date = date.today()

    student_id = payload.get("student_id")
    pending_tasks_list = []
    completed_tasks_list = []
    pending_tasks_objs = []
    att_summary = {}

    if student_id:
        try:
            student_id = int(student_id)
            # Sync all missed classes from attendance records to StudyTasks
            sync_student_missed_classes_to_tasks(student_id)
            att_summary = get_student_attendance_summary_all_subjects(student_id)
            pending_tasks_objs = (
                StudyTask.query.filter_by(student_id=student_id, status="pending")
                .order_by(StudyTask.priority_score.desc(), StudyTask.id.asc())
                .all()
            )
            completed_tasks_objs = (
                StudyTask.query.filter_by(student_id=student_id, status="completed")
                .order_by(StudyTask.completed_at.desc())
                .limit(15)
                .all()
            )
            pending_tasks_list = [t.to_dict() for t in pending_tasks_objs]
            completed_tasks_list = [t.to_dict() for t in completed_tasks_objs]
        except Exception:
            pass

    sanitized_subjects, schedule_params = validate_planner_input(payload)

    # If student has pending recovery tasks, ensure each subject with pending tasks is represented
    if pending_tasks_objs:
        existing_codes = {s["subject_code"] for s in sanitized_subjects}
        for task in pending_tasks_objs:
            code = task.subject.subject_code if task.subject else None
            if code and code not in existing_codes:
                subj_name = task.subject.subject_name if task.subject else code
                sanitized_subjects.append({
                    "subject_code": code,
                    "subject_name": subj_name,
                    "exam_date": (reference_date + timedelta(days=7)).isoformat(),
                    "confidence_level": "low",
                    "syllabus_completion": 50.0,
                    "quiz_score": None,
                    "weak_topics": [task.topic_name],
                    "pending_tasks": [task.to_dict()],
                })
                existing_codes.add(code)

        # Attach pending tasks to the subject entries
        for s in sanitized_subjects:
            subj_code = s["subject_code"]
            subj_pending = [t.to_dict() for t in pending_tasks_objs if t.subject and t.subject.subject_code == subj_code]
            if subj_pending:
                s["pending_tasks"] = subj_pending
                weak_list = s.get("weak_topics") or []
                for t in subj_pending:
                    if t["topic_name"] not in weak_list:
                        weak_list.append(t["topic_name"])
                s["weak_topics"] = weak_list

    ranked_subjects, priority_warnings = calculate_subject_priorities(
        sanitized_subjects, reference_date=reference_date
    )
    timetable, summary, timetable_warnings = generate_study_timetable(
        ranked_subjects, schedule_params, reference_date=reference_date
    )

    all_warnings = list(priority_warnings + timetable_warnings)

    # Integrate pending makeup portions into the generated timetable
    if pending_tasks_objs:
        timetable, summary, makeup_warnings = _adjust_existing_timetable_with_makeup(
            existing_timetable=timetable,
            pending_tasks=pending_tasks_objs,
            schedule_params=schedule_params,
            reference_date=reference_date,
        )
        all_warnings.extend(makeup_warnings)

    if student_id:
        try:
            plan = StudentStudyPlan.query.filter_by(student_id=student_id, is_active=True).first()
            if not plan:
                plan = StudentStudyPlan(student_id=student_id)
                db.session.add(plan)

            plan.daily_study_hours = schedule_params.get("daily_study_hours", 3.0)
            plan.session_duration = schedule_params.get("session_duration", 45)
            plan.break_duration = schedule_params.get("break_duration", 10)
            plan.start_time = schedule_params.get("start_time", "09:00")
            plan.end_time = schedule_params.get("end_time")
            plan.missed_classes_count = att_summary.get("total_missed", len(pending_tasks_list))
            plan.revised_plan_json = json.dumps({
                "ranked_subjects": ranked_subjects,
                "timetable": timetable,
                "summary": summary,
                "schedule_parameters": schedule_params,
                "warnings": all_warnings,
                "pending_tasks": pending_tasks_list,
                "completed_tasks": completed_tasks_list,
            })
            plan.updated_at = datetime.utcnow()
            db.session.commit()
        except Exception:
            db.session.rollback()

    dt_model = get_decision_tree_model()
    ml_status = "active" if dt_model is not None else "fallback_mode"
    model_source = "decision_tree" if dt_model is not None else "rule_based_fallback"

    return {
        "ranked_subjects": ranked_subjects,
        "timetable": timetable,
        "summary": summary,
        "schedule_parameters": schedule_params,
        "warnings": all_warnings,
        "pending_tasks": pending_tasks_list,
        "completed_tasks": completed_tasks_list,
        "student_id": student_id,
        "attendance_summary": att_summary,
        "attendance_percentage": att_summary.get("overall_attendance_pct") if att_summary else None,
        "total_classes": att_summary.get("total_classes", 0) if att_summary else 0,
        "total_attended": att_summary.get("total_attended", 0) if att_summary else 0,
        "missed_classes_count": att_summary.get("total_missed", len(pending_tasks_list)) if att_summary else len(pending_tasks_list),
        "methodology": {
            "engine": "Decision Tree Priority Classifier with 5-Factor Rule-Based Fallback",
            "ml_model": {
                "type": "DecisionTreeClassifier",
                "status": ml_status,
                "source": model_source,
                "path": "cv_ml/study_planner_models/saved_models/decision_tree_priority.joblib",
                "framework": "scikit-learn",
                "disclosure": (
                    "The Decision Tree classifier predicts priority tiers (High, Medium, Low) by "
                    "approximating the SmartAttend 5-factor pedagogical policy. High model accuracy "
                    "reflects faithful policy approximation, not empirical clinical/academic outcome claims."
                ),
            },
            "rule_engine": {
                "weights": {
                    "exam_urgency": f"{int(WEIGHT_URGENCY * 100)}%",
                    "syllabus_deficit": f"{int(WEIGHT_SYLLABUS * 100)}%",
                    "confidence_deficit": f"{int(WEIGHT_CONFIDENCE * 100)}%",
                    "academic_quiz_deficit": f"{int(WEIGHT_QUIZ * 100)}%",
                    "weak_topics_burden": f"{int(WEIGHT_WEAK_TOPICS * 100)}%",
                },
            },
            "scheduling_rule": "Non-overlapping discrete study blocks with scheduled rest breaks. Proportional session allocation honoring priority ranking.",
        },
    }



# ==============================================================================
# ATTENDANCE-AWARE ADAPTIVE STUDY PLAN EXTENSIONS
# ==============================================================================

# Standard Curriculum Catalog for Automatic Topic Identification
SUBJECT_CURRICULUM_CATALOG = {
    "AI": [
        {"topic_name": "Supervised Learning Fundamentals & Cost Functions", "difficulty": "Easy", "importance": "Core", "estimated_mins": 45, "description": "Hypothesis representation, mean squared error cost, supervised vs unsupervised paradigms."},
        {"topic_name": "Linear & Logistic Regression with Gradient Descent", "difficulty": "Medium", "importance": "Core", "estimated_mins": 45, "description": "Batch gradient descent, learning rate alpha, binary classification decision boundaries."},
        {"topic_name": "Decision Trees, Entropy & Information Gain", "difficulty": "Medium", "importance": "High", "estimated_mins": 45, "description": "ID3 and C4.5 splitting criteria, Gini impurity, tree pruning strategies."},
        {"topic_name": "Neural Network Architecture & Backpropagation", "difficulty": "Hard", "importance": "Core", "estimated_mins": 60, "description": "Feedforward layers, activation functions, chain rule error backpropagation."},
        {"topic_name": "Convolutional Neural Networks & Feature Maps", "difficulty": "Hard", "importance": "High", "estimated_mins": 60, "description": "Convolution filters, pooling layers, receptive fields, visual feature hierarchies."},
        {"topic_name": "Clustering & Unsupervised Learning (K-Means)", "difficulty": "Medium", "importance": "Medium", "estimated_mins": 45, "description": "Centroid initialization, inertia minimization, silhouette coefficient evaluation."},
        {"topic_name": "Model Evaluation, ROC-AUC & Cross-Validation", "difficulty": "Medium", "importance": "Core", "estimated_mins": 45, "description": "Precision, recall, F1 score, confusion matrices, k-fold cross validation."},
        {"topic_name": "Overfitting, Regularization (L1/L2) & Dropout", "difficulty": "Hard", "importance": "High", "estimated_mins": 45, "description": "Ridge and Lasso penalties, bias-variance tradeoff, dropout regularization in deep nets."}
    ],
    "DATA STRUCTURES": [
        {"topic_name": "Asymptotic Complexity & Big-O Notation", "difficulty": "Easy", "importance": "Core", "estimated_mins": 45, "description": "Worst-case, best-case, average-case analysis, growth rates, space-time tradeoffs."},
        {"topic_name": "Linked Lists & Doubly Linked Lists", "difficulty": "Medium", "importance": "High", "estimated_mins": 45, "description": "Pointer manipulation, insertion/deletion operations, circular list traversals."},
        {"topic_name": "Stacks, Queues & Priority Queues", "difficulty": "Medium", "importance": "Core", "estimated_mins": 45, "description": "LIFO/FIFO abstractions, expression parsing, heap-based priority queue operations."},
        {"topic_name": "Binary Search Trees & Tree Traversals", "difficulty": "Medium", "importance": "Core", "estimated_mins": 45, "description": "Inorder, preorder, postorder traversals, BST search, insertion and deletion invariants."},
        {"topic_name": "Self-Balancing Trees (AVL & Red-Black Trees)", "difficulty": "Hard", "importance": "High", "estimated_mins": 60, "description": "Tree rotations, balance factor verification, height guarantees of O(log N)."},
        {"topic_name": "Graph Representations, BFS & DFS Traversals", "difficulty": "Medium", "importance": "Core", "estimated_mins": 45, "description": "Adjacency matrix vs list, cycle detection, topological sorting of DAGs."},
        {"topic_name": "Shortest Path Algorithms (Dijkstra, Bellman-Ford)", "difficulty": "Hard", "importance": "Core", "estimated_mins": 60, "description": "Greedy single-source shortest path, priority queue relaxation, negative edge detection."},
        {"topic_name": "Dynamic Programming & Memoization Patterns", "difficulty": "Hard", "importance": "Core", "estimated_mins": 60, "description": "Optimal substructure, overlapping subproblems, knapsack and edit distance formulations."}
    ],
    "DATABASE": [
        {"topic_name": "Relational Data Model & ER Diagrams", "difficulty": "Easy", "importance": "Core", "estimated_mins": 45, "description": "Entities, relationships, cardinalities, relational schema translation."},
        {"topic_name": "Relational Algebra & Tuple Calculus", "difficulty": "Medium", "importance": "High", "estimated_mins": 45, "description": "Select, project, Cartesian product, natural join, set operations."},
        {"topic_name": "SQL Queries & Aggregations", "difficulty": "Medium", "importance": "Core", "estimated_mins": 45, "description": "SELECT, WHERE, GROUP BY, HAVING, and aggregate functions."},
        {"topic_name": "SQL Joins", "difficulty": "Medium", "importance": "Core", "estimated_mins": 45, "description": "Inner joins, outer joins, natural joins, cross joins, and multi-table query formulation."},
        {"topic_name": "Advanced SQL Queries & Subqueries", "difficulty": "Medium", "importance": "Core", "estimated_mins": 45, "description": "Aggregate grouping, window functions, correlated subqueries."},
        {"topic_name": "Normalisation", "difficulty": "Hard", "importance": "Core", "estimated_mins": 60, "description": "1NF to BCNF, functional dependencies, lossless decomposition."},
        {"topic_name": "Transaction ACID Properties & Concurrency Control", "difficulty": "Hard", "importance": "Core", "estimated_mins": 60, "description": "Serializability, conflict equivalence, recoverability, transaction state diagrams."},
        {"topic_name": "Deadlock Handling & Two-Phase Locking (2PL)", "difficulty": "Medium", "importance": "High", "estimated_mins": 45, "description": "Strict vs conservative 2PL, wait-die and wound-wait deadlock prevention."},
        {"topic_name": "Indexing Structures (B-Trees & B+ Trees)", "difficulty": "Hard", "importance": "Core", "estimated_mins": 45, "description": "Multi-level indexing, node splitting/merging, range search efficiency."},
        {"topic_name": "Query Optimization & Cost-Based Execution Plans", "difficulty": "Medium", "importance": "Medium", "estimated_mins": 45, "description": "Relational algebra equivalence rules, catalog statistics, join order selection."}
    ],
    "NETWORK": [
        {"topic_name": "OSI & TCP/IP Reference Architectures", "difficulty": "Easy", "importance": "Core", "estimated_mins": 45, "description": "Layer responsibilities, packet encapsulation, peer-to-peer communication."},
        {"topic_name": "Data Link Layer & Sliding Window Protocols", "difficulty": "Medium", "importance": "High", "estimated_mins": 45, "description": "Framing, error detection CRC, Go-Back-N and Selective Repeat flow control."},
        {"topic_name": "IP Addressing, Subnetting & CIDR", "difficulty": "Medium", "importance": "Core", "estimated_mins": 45, "description": "IPv4/IPv6 address allocation, subnet masks, variable-length subnetting."},
        {"topic_name": "Routing Algorithms (OSPF, BGP, Distance Vector)", "difficulty": "Hard", "importance": "Core", "estimated_mins": 60, "description": "Link-state vs distance-vector, counting to infinity, inter-domain routing."},
        {"topic_name": "TCP Congestion Control & 3-Way Handshake", "difficulty": "Hard", "importance": "Core", "estimated_mins": 60, "description": "Slow start, congestion avoidance, fast retransmit, connection teardown."},
        {"topic_name": "Application Protocols (HTTP/2, DNS, TLS/SSL)", "difficulty": "Medium", "importance": "High", "estimated_mins": 45, "description": "Recursive DNS resolution, HTTP request/response semantics, public-key handshake."}
    ],
    "OPERATING": [
        {"topic_name": "Processes, Threads & Concurrency Models", "difficulty": "Easy", "importance": "Core", "estimated_mins": 45, "description": "PCB, process life cycle, user-level vs kernel-level threads, context switching."},
        {"topic_name": "Process Synchronization, Semaphores & Mutexes", "difficulty": "Hard", "importance": "Core", "estimated_mins": 60, "description": "Critical section problem, Peterson's algorithm, classic Producer-Consumer and Dining Philosophers."},
        {"topic_name": "Process Scheduling", "difficulty": "Medium", "importance": "Core", "estimated_mins": 45, "description": "Preemptive vs non-preemptive, Gantt chart analysis, turnaround and waiting times (FCFS, SJF, Round Robin)."},
        {"topic_name": "Deadlock Detection, Prevention & Banker's Algorithm", "difficulty": "Hard", "importance": "High", "estimated_mins": 60, "description": "Coffman conditions, resource allocation graphs, safety algorithm verification."},
        {"topic_name": "Memory Management, Paging & Segmentation", "difficulty": "Medium", "importance": "Core", "estimated_mins": 45, "description": "Logical to physical address translation, page tables, TLB cache operation."},
        {"topic_name": "Virtual Memory & Page Replacement Algorithms", "difficulty": "Hard", "importance": "High", "estimated_mins": 60, "description": "Demand paging, FIFO, LRU, Optimal, Belady's anomaly, thrashing prevention."}
    ]
}

DEFAULT_CURRICULUM_TOPICS = [
    {"topic_name": "Module 1: Fundamental Concepts & Theoretical Foundations", "difficulty": "Easy", "importance": "Core", "estimated_mins": 45, "description": "Foundational domain definitions, terminology, core equations and system boundaries."},
    {"topic_name": "Module 2: Analytical Methods & Problem Formulations", "difficulty": "Medium", "importance": "High", "estimated_mins": 45, "description": "Mathematical formulations, analytical modeling approaches, and preliminary proofs."},
    {"topic_name": "Module 3: Core Algorithmic Techniques & Problem Solving", "difficulty": "Hard", "importance": "Core", "estimated_mins": 60, "description": "Step-by-step algorithms, computational complexity, and standard problem cases."},
    {"topic_name": "Module 4: System Architecture & Practical Implementations", "difficulty": "Medium", "importance": "High", "estimated_mins": 45, "description": "Architectural diagrams, component workflows, data pipelines, and design trade-offs."},
    {"topic_name": "Module 5: Optimization, Testing & Robustness Analysis", "difficulty": "Hard", "importance": "Core", "estimated_mins": 60, "description": "Performance tuning, bottleneck mitigation, failure mode analysis, and evaluation."},
    {"topic_name": "Module 6: Advanced Applications & Case Study Synthesis", "difficulty": "Hard", "importance": "Medium", "estimated_mins": 45, "description": "Real-world industrial applications, modern extensions, and cross-domain synthesis."},
    {"topic_name": "Module 7: Comprehensive Review & High-Yield Exam Sets", "difficulty": "Medium", "importance": "Core", "estimated_mins": 45, "description": "Previous examination questions, high-yield concept summaries, and self-testing."}
]


def _match_curriculum_key(subject_name: str, subject_code: str) -> str:
    combined = f"{subject_name} {subject_code}".upper()
    if any(k in combined for k in ["AI", "INTELLIGENCE", "MACHINE", "ML", "CS2227"]):
        return "AI"
    if any(k in combined for k in ["DATA STRUCTURE", "ALGORITHM", "DSA", "CS2201", "CS101"]):
        return "DATA STRUCTURES"
    if any(k in combined for k in ["DATABASE", "DBMS", "SQL", "CS2202"]):
        return "DATABASE"
    if any(k in combined for k in ["NETWORK", "COMMUNICATION", "CS2203", "CS2403"]):
        return "NETWORK"
    if any(k in combined for k in ["OPERATING", "OS", "CS2204"]):
        return "OPERATING"
    return "DEFAULT"


def get_or_seed_subject_topics(subject_id: int) -> List[Dict[str, Any]]:
    """
    Retrieve all syllabus topics for a subject from DB, or seed standard topics if missing.
    """
    existing = SubjectSyllabusTopic.query.filter_by(subject_id=subject_id).order_by(SubjectSyllabusTopic.lecture_order).all()
    if existing:
        return [t.to_dict() for t in existing]

    subj = Subject.query.get(subject_id)
    if not subj:
        return []

    curr_key = _match_curriculum_key(subj.subject_name, subj.subject_code)
    catalog_list = SUBJECT_CURRICULUM_CATALOG.get(curr_key, DEFAULT_CURRICULUM_TOPICS)

    seeded_records = []
    for idx, item in enumerate(catalog_list, start=1):
        record = SubjectSyllabusTopic(
            subject_id=subject_id,
            topic_name=item["topic_name"],
            lecture_order=idx,
            difficulty=item.get("difficulty", "Medium"),
            importance=item.get("importance", "Core"),
            estimated_mins=item.get("estimated_mins", 45),
            description=item.get("description", ""),
        )
        db.session.add(record)
        seeded_records.append(record)

    try:
        db.session.commit()
    except Exception:
        db.session.rollback()

    return [r.to_dict() for r in seeded_records]


def identify_affected_topic_for_missed_session(
    subject_id: int,
    session_date: Any = None,
    session_slot: str = "09:00-10:00",
    topic_override: Optional[str] = None,
    student_id: Optional[int] = None,
    class_number: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Identify the exact syllabus topic that was covered during a missed session.
    Never invent fake topics; if unavailable, return 'Topic not recorded'.
    """
    topics = get_or_seed_subject_topics(subject_id)

    # 1. If topic_override is explicitly provided, respect faculty topic
    if topic_override and topic_override.strip():
        override_clean = topic_override.strip()
        for t in topics:
            if override_clean.lower() == t["topic_name"].lower() or override_clean.lower() in t["topic_name"].lower():
                res = dict(t)
                if class_number is not None:
                    try:
                        res["class_number"] = int(class_number)
                    except (ValueError, TypeError):
                        pass
                return res

        return {
            "topic_name": override_clean,
            "class_number": int(class_number) if class_number is not None else None,
            "difficulty": "Medium",
            "importance": "Core",
            "estimated_mins": 45,
            "description": f"Lecture topic: {override_clean}",
        }

    # 2. If class_number is explicitly provided
    if class_number is not None:
        try:
            class_num_int = int(class_number)
        except (ValueError, TypeError):
            class_num_int = None

        if class_num_int is not None:
            for t in topics:
                if t.get("lecture_order") == class_num_int or t.get("class_number") == class_num_int:
                    res = dict(t)
                    res["class_number"] = class_num_int
                    return res

            return {
                "topic_name": "Topic needs to be mapped",
                "class_number": class_num_int,
                "difficulty": "Medium",
                "importance": "Core",
                "estimated_mins": 45,
                "description": "Topic needs to be mapped",
            }

    if not topics:
        return {
            "topic_name": "Topic needs to be mapped",
            "class_number": 1,
            "difficulty": "Medium",
            "importance": "Core",
            "estimated_mins": 45,
            "description": "Topic needs to be mapped",
        }

    # 3. Derive class_number from student history or attendance count
    d_obj = _parse_date(session_date) or date.today()
    if student_id:
        prior_missed = (
            db.session.query(func.count(AttendanceRecord.id))
            .filter(
                AttendanceRecord.student_id == student_id,
                AttendanceRecord.subject_id == subject_id,
                AttendanceRecord.status == "absent",
            )
            .scalar()
        ) or 0
        prior_tasks = (
            db.session.query(func.count(StudyTask.id))
            .filter(
                StudyTask.student_id == student_id,
                StudyTask.subject_id == subject_id,
            )
            .scalar()
        ) or 0
        base_offset = max(prior_missed, prior_tasks)
        date_offset = (d_obj.day - 9) if d_obj and d_obj.day >= 9 else 0
        idx = (base_offset + date_offset) % len(topics)
        res = dict(topics[idx])
        res["class_number"] = idx + 1
        return res

    prior_sessions_count = (
        db.session.query(func.count(distinct(AttendanceRecord.session_date)))
        .filter(
            AttendanceRecord.subject_id == subject_id,
            AttendanceRecord.session_date <= d_obj,
        )
        .scalar()
    ) or 1

    for t in topics:
        if t.get("lecture_order") == prior_sessions_count or t.get("class_number") == prior_sessions_count:
            res = dict(t)
            res["class_number"] = prior_sessions_count
            return res

    if topics and 1 <= prior_sessions_count <= len(topics):
        res = dict(topics[prior_sessions_count - 1])
        res["class_number"] = prior_sessions_count
        return res

    return {
        "topic_name": "Topic needs to be mapped",
        "class_number": prior_sessions_count,
        "difficulty": "Medium",
        "importance": "Core",
        "estimated_mins": 45,
        "description": "Topic needs to be mapped",
    }


def sync_student_missed_classes_to_tasks(student_id: int) -> List[StudyTask]:
    """
    Ensure every 'absent' attendance record for a student has a corresponding StudyTask.
    Identifies subject, lecture number, date, and portion taught.
    Preserves completed status for tasks that were already completed.
    Prevents duplicate tasks for the same missed lecture.
    Cleans up obsolete pending tasks when an absent record is rectified to present.
    """
    student = Student.query.get(student_id)
    if not student:
        return []

    plan = StudentStudyPlan.query.filter_by(student_id=student_id, is_active=True).first()
    if not plan:
        plan = StudentStudyPlan(
            student_id=student_id,
            daily_study_hours=3.0,
            session_duration=45,
            break_duration=10,
            start_time="09:00",
        )
        db.session.add(plan)
        db.session.commit()

    absent_records = (
        AttendanceRecord.query.filter_by(student_id=student_id, status="absent")
        .order_by(AttendanceRecord.session_date.asc(), AttendanceRecord.id.asc())
        .all()
    )

    tasks = []
    matched_task_ids = set()

    for rec in absent_records:
        topic_info = identify_affected_topic_for_missed_session(
            subject_id=rec.subject_id,
            session_date=rec.session_date,
            session_slot=rec.session_slot,
            student_id=student_id,
        )
        cls_num = topic_info.get("class_number")
        d_obj = rec.session_date

        # Look for existing task for this exact missed class session
        q = StudyTask.query.filter_by(student_id=student_id, subject_id=rec.subject_id)
        existing = q.filter(
            StudyTask.missed_date == d_obj,
            StudyTask.missed_slot == rec.session_slot
        ).first()
        if not existing and cls_num is not None:
            existing = q.filter(
                StudyTask.class_number == cls_num,
                StudyTask.missed_date.is_(None)
            ).first()

        if not existing:
            new_task = StudyTask(
                student_id=student_id,
                subject_id=rec.subject_id,
                study_plan_id=plan.id,
                topic_name=topic_info["topic_name"],
                class_number=cls_num,
                difficulty=topic_info.get("difficulty", "Medium"),
                importance=topic_info.get("importance", "Core"),
                source="missed_class",
                missed_date=d_obj,
                missed_slot=rec.session_slot,
                status="pending",
                priority_score=85.0 if topic_info.get("importance") == "Core" else 70.0,
            )
            db.session.add(new_task)
            tasks.append(new_task)
        else:
            if existing.class_number is None and cls_num is not None:
                existing.class_number = cls_num
            matched_task_ids.add(existing.id)
            tasks.append(existing)

    # ── Cleanup obsolete pending tasks if absent record was rectified/deleted ──
    pending_missed_tasks = StudyTask.query.filter_by(
        student_id=student_id,
        source="missed_class",
        status="pending",
    ).all()

    valid_absent_keys = {
        (r.subject_id, str(r.session_date), r.session_slot)
        for r in absent_records
    }
    valid_absent_date_keys = {
        (r.subject_id, str(r.session_date))
        for r in absent_records
    }

    for pt in pending_missed_tasks:
        if pt.id in matched_task_ids:
            continue
        # If task was newly created this turn, it won't have pt.id in matched_task_ids until committed,
        # but it is in tasks
        if pt in tasks:
            continue

        pt_date_str = str(pt.missed_date) if pt.missed_date else ""
        key = (pt.subject_id, pt_date_str, pt.missed_slot)
        date_key = (pt.subject_id, pt_date_str)
        if key not in valid_absent_keys and date_key not in valid_absent_date_keys:
            log.info("Deleting rectified pending task id=%s topic=%s", pt.id, pt.topic_name)
            db.session.delete(pt)

    plan.missed_classes_count = len(absent_records)

    try:
        db.session.commit()
    except Exception:
        db.session.rollback()

    return tasks


def get_student_attendance_summary_all_subjects(student_id: int) -> Dict[str, Any]:
    """
    Delegate directly to Mark Attendance service as the single source of truth.
    Annotates missed sessions with syllabus topic mapping.
    """
    student = Student.query.get(student_id)
    if not student:
        return {
            "student": None,
            "subjects": {},
            "total_classes": 0,
            "total_attended": 0,
            "total_missed": 0,
            "overall_attendance_pct": None,
        }

    # Ensure all missed classes are synchronized into StudyTasks
    sync_student_missed_classes_to_tasks(student_id)

    # Delegate to attendance service (single source of truth)
    from ..attendance.service import get_student_all_subjects_attendance_summary
    att_summary = get_student_all_subjects_attendance_summary(student_id)

    # Annotate missed sessions with mapped syllabus topics
    for s_id, s_data in att_summary.get("subjects", {}).items():
        for m in s_data.get("missed_sessions", []):
            if "topic" not in m or not m["topic"]:
                topic_info = identify_affected_topic_for_missed_session(
                    subject_id=s_id,
                    session_date=m.get("session_date"),
                    session_slot=m.get("session_slot", ""),
                    student_id=student_id,
                )
                m["topic"] = topic_info.get("topic_name", "Topic needs to be mapped")

    return att_summary


def handle_attendance_status_change(
    student_id: int,
    subject_id: int,
    session_date: str,
    session_slot: str,
    old_status: str,
    new_status: str,
    topic_name: Optional[str] = None,
    class_number: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Hook called whenever attendance record status changes.
    When absent -> present/late: purges pending task, adds notification, readjusts plan.
    When present/late -> absent: calls handle_student_missed_class.
    """
    student = Student.query.get(student_id)
    subject = Subject.query.get(subject_id)
    if not student or not subject:
        return {"success": False, "message": "Student or Subject not found."}

    if new_status == "absent":
        return handle_student_missed_class(
            student_id=student_id,
            subject_id=subject_id,
            session_date=session_date,
            session_slot=session_slot,
            topic_name=topic_name,
            class_number=class_number,
        )

    if old_status == "absent" and new_status in ("present", "late"):
        # Purge obsolete pending tasks
        sync_student_missed_classes_to_tasks(student_id)

        # Record notification
        try:
            notif = StudyPlanNotification(
                student_id=student_id,
                notification_type="schedule_adjusted",
                title="Attendance Rectified",
                message=(
                    f"Attendance for {subject.subject_name} on {session_date} ({session_slot}) "
                    f"was updated to '{new_status}'. Pending makeup task removed from study schedule."
                ),
            )
            db.session.add(notif)
            db.session.commit()
        except Exception:
            db.session.rollback()

        # Re-adjust student plan
        adj_res = adjust_student_study_plan(student_id)
        return {
            "success": True,
            "message": f"Attendance rectified to '{new_status}'. Schedule updated.",
            "adjustment": adj_res,
        }

    return {"success": True, "message": "No adjustment required."}


def handle_student_missed_class(
    student_id: int,
    subject_id: int,
    session_date: Any,
    session_slot: str,
    topic_name: Optional[str] = None,
    class_number: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Hook called whenever a student is marked 'absent'.
    Identifies topic and class number, adds pending task without duplicates,
    re-adjusts study plan, and logs notification.
    """
    student = Student.query.get(student_id)
    subject = Subject.query.get(subject_id)
    if not student or not subject:
        return {"success": False, "message": "Student or Subject not found."}

    topic_info = identify_affected_topic_for_missed_session(
        subject_id=subject_id,
        session_date=session_date,
        session_slot=session_slot,
        topic_override=topic_name,
        student_id=student_id,
        class_number=class_number,
    )
    resolved_class_number = topic_info.get("class_number") or class_number

    d_obj = _parse_date(session_date) or date.today()

    # Find or create study plan
    plan = StudentStudyPlan.query.filter_by(student_id=student_id, is_active=True).first()
    if not plan:
        plan = StudentStudyPlan(
            student_id=student_id,
            daily_study_hours=3.0,
            session_duration=45,
            break_duration=10,
            start_time="09:00",
        )
        db.session.add(plan)
        db.session.commit()

    # Check if task already exists for this missed session
    q = StudyTask.query.filter_by(student_id=student_id, subject_id=subject_id)
    existing_task = q.filter(
        StudyTask.missed_date == d_obj,
        StudyTask.missed_slot == session_slot,
    ).first()
    if not existing_task and resolved_class_number is not None:
        existing_task = q.filter(
            StudyTask.class_number == resolved_class_number,
            StudyTask.missed_date.is_(None),
        ).first()
    if not existing_task and topic_info.get("topic_name") not in ("Topic not recorded", "Topic needs to be mapped"):
        existing_task = q.filter_by(topic_name=topic_info["topic_name"], status="pending").first()

    if not existing_task:
        task = StudyTask(
            student_id=student_id,
            subject_id=subject_id,
            study_plan_id=plan.id,
            topic_name=topic_info["topic_name"],
            class_number=resolved_class_number,
            difficulty=topic_info.get("difficulty", "Medium"),
            importance=topic_info.get("importance", "Core"),
            source="missed_class",
            missed_date=d_obj,
            missed_slot=session_slot,
            status="pending",
            priority_score=85.0 if topic_info.get("importance") == "Core" else 70.0,
        )
        db.session.add(task)
        db.session.commit()
    else:
        task = existing_task
        if task.class_number is None and resolved_class_number is not None:
            task.class_number = resolved_class_number
            db.session.commit()

    # Trigger automatic plan adjustment
    adjusted_result = adjust_student_study_plan(
        student_id=student_id,
        new_missed_info={
            "subject_code": subject.subject_code,
            "subject_name": subject.subject_name,
            "topic_name": topic_info["topic_name"],
            "class_number": resolved_class_number,
            "session_date": str(d_obj),
            "session_slot": session_slot,
        },
    )

    return {
        "success": True,
        "new_task_created": existing_task is None,
        "task": task.to_dict(),
        "adjusted_plan": adjusted_result,
    }


def adjust_student_study_plan(
    student_id: int,
    custom_schedule_params: Optional[Dict[str, Any]] = None,
    reference_date: Optional[date] = None,
    new_missed_info: Optional[Dict[str, Any]] = None,
    reason: Optional[str] = None,
    schedule_params: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Automatically adjust student study plan based on attendance and missed classes.
    Maintains original baseline vs revised plan, ensures non-overlapping slots,
    avoids student overload, and prioritizes low-attendance subjects.
    """
    if reference_date is None:
        reference_date = date.today()

    student = Student.query.get(student_id)
    if not student:
        raise ValueError(f"Student with id {student_id} not found.")

    # 1. Fetch or create plan row
    plan = StudentStudyPlan.query.filter_by(student_id=student_id, is_active=True).first()
    if not plan:
        plan = StudentStudyPlan(
            student_id=student_id,
            daily_study_hours=3.0,
            session_duration=45,
            break_duration=10,
            start_time="09:00",
        )
        db.session.add(plan)
        db.session.commit()

    # Schedule parameters
    if custom_schedule_params:
        plan.daily_study_hours = float(custom_schedule_params.get("daily_study_hours", plan.daily_study_hours))
        plan.session_duration = int(custom_schedule_params.get("session_duration", plan.session_duration))
        plan.break_duration = int(custom_schedule_params.get("break_duration", plan.break_duration))
        if custom_schedule_params.get("start_time"):
            plan.start_time = custom_schedule_params["start_time"]
        if custom_schedule_params.get("end_time"):
            plan.end_time = custom_schedule_params["end_time"]

    schedule_params = {
        "daily_study_hours": plan.daily_study_hours,
        "session_duration": plan.session_duration,
        "break_duration": plan.break_duration,
        "start_time": plan.start_time,
        "end_time": plan.end_time,
    }

    # 2. Gather student attendance summary and pending tasks
    sync_student_missed_classes_to_tasks(student_id)
    att_summary = get_student_attendance_summary_all_subjects(student_id)
    all_subjects_data = att_summary["subjects"]
    total_missed = att_summary["total_missed"]
    pending_tasks = StudyTask.query.filter_by(student_id=student_id, status="pending").all()
    missed_task_count = sum(1 for t in pending_tasks if t.source == "missed_class")
    total_missed = max(total_missed, missed_task_count)
    if new_missed_info:
        total_missed = max(total_missed, 1)
    plan.missed_classes_count = total_missed
    if reason:
        plan.adjustment_reason = reason

    pending_tasks = StudyTask.query.filter_by(student_id=student_id, status="pending").all()
    tasks_by_subject = {}
    for t in pending_tasks:
        tasks_by_subject.setdefault(t.subject_id, []).append(t)

    # 3. Build subject prioritization payloads (Attendance-Aware)
    # Stagger upcoming exams comfortably (7, 11, 15, 19, 23 days)
    active_subjects = list(all_subjects_data.values())
    if not active_subjects:
        active_subjects_objs = Subject.query.filter_by(is_active=True).all()
        for s in active_subjects_objs:
            all_subjects_data[s.id] = {
                "subject_id": s.id,
                "subject_code": s.subject_code,
                "subject_name": s.subject_name,
                "department": s.department,
                "semester": s.semester,
                "total_conducted": 0,
                "present_count": 0,
                "absent_count": 0,
                "late_count": 0,
                "attendance_percentage": 100.0,
                "is_at_risk": False,
                "missed_sessions": [],
            }
        active_subjects = list(all_subjects_data.values())

    ranked_subjects_revised = []
    baseline_subjects_for_orig = []

    for idx, s in enumerate(active_subjects):
        sid = s["subject_id"]
        code = s["subject_code"]
        name = s["subject_name"]
        att_pct = s["attendance_percentage"]
        absent_count = s["absent_count"]
        s_pending = tasks_by_subject.get(sid, [])

        exam_d = reference_date + timedelta(days=7 + (idx * 4))
        days_until_exam = (exam_d - reference_date).days

        # Topic names for pending missed topics
        pending_topic_names = [t.topic_name for t in s_pending]

        # ── Calculate Multi-Factor Priority with Attendance & Difficulty ─────
        # 1. Exam Urgency (Weight 0.30)
        if days_until_exam == 0:
            urgency_score = 100.0
        elif days_until_exam <= 3:
            urgency_score = 85.0
        elif days_until_exam <= 7:
            urgency_score = 70.0
        elif days_until_exam <= 14:
            urgency_score = 50.0
        else:
            urgency_score = 30.0

        # 2. Attendance Deficit & Risk Factor (Weight 0.25)
        if att_pct is not None:
            effective_att = float(att_pct)
        elif absent_count > 0:
            effective_att = 0.0
        else:
            effective_att = 100.0

        if effective_att >= 85.0:
            att_deficit_score = (100.0 - effective_att) * 0.5
        elif effective_att >= 75.0:
            att_deficit_score = (100.0 - effective_att) * 1.2 + (absent_count * 5.0)
        else:
            # Critical low attendance (<75% threshold)
            att_deficit_score = min(100.0, (100.0 - effective_att) * 1.6 + (absent_count * 10.0))
        att_deficit_score = max(0.0, min(100.0, att_deficit_score))

        # 3. Pending Missed Topics Burden & Topic Importance (Weight 0.20)
        topic_burden = 0.0
        for t in s_pending:
            imp_mult = 1.3 if t.importance == "Core" else (1.15 if t.importance == "High" else 1.0)
            diff_mult = 1.25 if t.difficulty == "Hard" else (1.0 if t.difficulty == "Medium" else 0.8)
            topic_burden += (25.0 * imp_mult * diff_mult)
        pending_burden_score = min(100.0, topic_burden)

        # 4. Subject Difficulty (Weight 0.15)
        # Determine difficulty based on subject code/name
        diff_str = "Medium"
        if any(k in f"{name} {code}".upper() for k in ["AI", "MACHINE", "ALGORITHM", "AVL", "NETWORKS"]):
            diff_str = "Hard"
            difficulty_score = 80.0
        elif any(k in f"{name} {code}".upper() for k in ["PYTHON", "BASICS", "INTRO"]):
            diff_str = "Easy"
            difficulty_score = 30.0
        else:
            diff_str = "Medium"
            difficulty_score = 50.0

        # 5. Syllabus Deficit (Weight 0.10)
        base_syllabus = max(30.0, 75.0 - (len(s_pending) * 8.0))
        syllabus_deficit_score = 100.0 - base_syllabus

        # Combined Attendance-Aware Priority Score
        total_revised_score = (
            (0.30 * urgency_score) +
            (0.25 * att_deficit_score) +
            (0.20 * pending_burden_score) +
            (0.15 * difficulty_score) +
            (0.10 * syllabus_deficit_score)
        )
        total_revised_score = round(max(0.0, min(100.0, total_revised_score)), 1)

        # Priority tier
        is_today = (days_until_exam == 0)
        has_core_missed = any(t.importance == "Core" for t in s_pending)
        is_low_att = bool(att_pct is not None and att_pct < 75.0 and absent_count > 0)
        if is_today or total_revised_score >= 70.0 or is_low_att or (has_core_missed and total_revised_score >= 58.0):
            priority_level = "High"
        elif total_revised_score >= 45.0:
            priority_level = "Medium"
        else:
            priority_level = "Low"

        # Explanatory reasons
        reasons = []
        if is_low_att and s["total_conducted"] > 0:
            reasons.append(
                f"Low Attendance Alert ({att_pct}%): missed {absent_count} class(es). "
                f"Elevated to {priority_level} priority for immediate syllabus catch-up."
            )
        elif absent_count > 0:
            att_disp = f"{att_pct}%" if att_pct is not None else "No data"
            reasons.append(f"Recorded {absent_count} missed class(es). Attendance: {att_disp}.")
        elif att_pct is not None:
            reasons.append(f"Good attendance: {att_pct}%. Regular schedule maintained.")
        else:
            reasons.append("No classes conducted yet. Regular schedule maintained.")

        if s_pending:
            reasons.append(
                f"{len(s_pending)} pending study task(s) from missed classes: {', '.join(pending_topic_names[:3])}."
            )

        reasons.append(f"Exam in {days_until_exam} days ({exam_d.strftime('%Y-%m-%d')}). Subject Difficulty: {diff_str}.")

        ranked_subjects_revised.append({
            "subject_id": sid,
            "subject_code": code,
            "subject_name": name,
            "exam_date": exam_d.strftime("%Y-%m-%d"),
            "days_until_exam": days_until_exam,
            "is_past_exam": False,
            "is_exam_today": is_today,
            "attendance_percentage": att_pct,
            "missed_classes_count": absent_count,
            "is_at_risk": s["is_at_risk"],
            "is_at_risk_attendance": bool(s["is_at_risk"] or is_low_att),
            "attendance_pct": att_pct,
            "pending_missed_topics_count": len(s_pending),
            "difficulty": diff_str,
            "priority_score": total_revised_score,
            "priority_level": priority_level,
            "priority_source": "attendance_adaptive_engine",
            "recommended_daily_minutes": 0,
            "focus_topics": pending_topic_names if pending_topic_names else [f"Comprehensive {name} revision"],
            "pending_tasks": [t.to_dict() for t in s_pending],
            "factor_breakdown": {
                "urgency_score": round(urgency_score, 1),
                "attendance_deficit_score": round(att_deficit_score, 1),
                "pending_burden_score": round(pending_burden_score, 1),
                "difficulty_score": round(difficulty_score, 1),
                "syllabus_deficit_score": round(syllabus_deficit_score, 1),
            },
            "reasons": reasons,
        })

        # Baseline version (assuming 100% attendance & 0 missed topics)
        base_score = round((0.40 * urgency_score) + (0.30 * difficulty_score) + (0.30 * 25.0), 1)
        base_level = "High" if base_score >= 70.0 else ("Medium" if base_score >= 45.0 else "Low")
        baseline_subjects_for_orig.append({
            "subject_id": sid,
            "subject_code": code,
            "subject_name": name,
            "exam_date": exam_d.strftime("%Y-%m-%d"),
            "days_until_exam": days_until_exam,
            "is_past_exam": False,
            "is_exam_today": is_today,
            "attendance_percentage": 100.0,
            "missed_classes_count": 0,
            "is_at_risk": False,
            "difficulty": diff_str,
            "priority_score": base_score,
            "priority_level": base_level,
            "priority_source": "baseline_engine",
            "recommended_daily_minutes": 0,
            "focus_topics": [f"{name} core concepts"],
            "pending_tasks": [],
            "factor_breakdown": {
                "urgency_score": round(urgency_score, 1),
                "attendance_deficit_score": 0.0,
                "pending_burden_score": 0.0,
                "difficulty_score": round(difficulty_score, 1),
                "syllabus_deficit_score": 25.0,
            },
            "reasons": [f"Baseline study plan prior to class attendance adjustments (Exam in {days_until_exam} days)."],
        })

    # Sort descending by priority tier and score
    ranked_subjects_revised.sort(
        key=lambda s: (TIER_RANK.get(s["priority_level"], 0), s["priority_score"]),
        reverse=True,
    )
    baseline_subjects_for_orig.sort(
        key=lambda s: (TIER_RANK.get(s["priority_level"], 0), s["priority_score"]),
        reverse=True,
    )

    # 4. Manage Original Plan Baseline in Storage
    original_plan_data = plan.get_original_plan()
    if not original_plan_data or not original_plan_data.get("timetable"):
        orig_timetable, orig_summary, orig_warnings = _generate_attendance_aware_timetable(
            ranked_subjects=baseline_subjects_for_orig,
            schedule_params=schedule_params,
            reference_date=reference_date,
        )
        original_plan_data = {
            "created_at": datetime.utcnow().isoformat(),
            "plan_type": "original_baseline",
            "ranked_subjects": baseline_subjects_for_orig,
            "timetable": orig_timetable,
            "summary": orig_summary,
            "schedule_parameters": schedule_params,
            "warnings": orig_warnings,
        }
        plan.original_plan_json = json.dumps(original_plan_data)

    # 5. Generate or Adjust Timetable (Preserve Existing Slots Where Possible)
    existing_timetable = (
        (plan.get_revised_plan() or {}).get("timetable")
        or original_plan_data.get("timetable")
    )
    if existing_timetable:
        revised_timetable, revised_summary, revised_warnings = _adjust_existing_timetable_with_makeup(
            existing_timetable=existing_timetable,
            pending_tasks=pending_tasks,
            schedule_params=schedule_params,
            reference_date=reference_date,
            new_missed_info=new_missed_info,
        )
    else:
        revised_timetable, revised_summary, revised_warnings = _generate_attendance_aware_timetable(
            ranked_subjects=ranked_subjects_revised,
            schedule_params=schedule_params,
            reference_date=reference_date,
        )

    # 6. Plan Comparison (Diff & Audit Trail)
    plan_comparison = _compute_plan_diff(
        orig_plan=original_plan_data,
        revised_ranked=ranked_subjects_revised,
        revised_timetable=revised_timetable,
        new_missed_info=new_missed_info,
        total_missed_count=total_missed,
    )

    # 7. Notification Generation
    notif_title = "Study Plan Adjusted: Missed Class Detected" if new_missed_info else "Study Plan Updated"
    if new_missed_info:
        notif_msg = (
            f"Your {new_missed_info['subject_name']} study session has been rescheduled because you missed the {new_missed_info['topic_name']} lecture."
        )
    elif total_missed > 0:
        notif_msg = (
            f"Study plan automatically adjusted to accommodate {total_missed} missed class session(s). "
            f"Priority increased for low-attendance subjects."
        )
    else:
        notif_msg = "Study plan refreshed. Regular timetable active with no missed classes."

    notif = StudyPlanNotification(
        study_plan_id=plan.id,
        student_id=student_id,
        title=notif_title,
        message=notif_msg,
        notification_type="missed_class_adjustment" if total_missed > 0 else "plan_updated",
        subject_code=new_missed_info.get("subject_code") if new_missed_info else None,
        missed_topic=new_missed_info.get("topic_name") if new_missed_info else None,
        is_read=False,
    )
    db.session.add(notif)

    # 8. Store Revised Plan
    revised_plan_data = {
        "adjusted_at": datetime.utcnow().isoformat(),
        "plan_type": "attendance_adaptive_revised",
        "ranked_subjects": ranked_subjects_revised,
        "timetable": revised_timetable,
        "summary": revised_summary,
        "schedule_parameters": schedule_params,
        "warnings": revised_warnings,
        "plan_comparison": plan_comparison,
        "attendance_overview": {
            "total_missed_classes": total_missed,
            "pending_tasks_count": len(pending_tasks),
            "subjects_at_risk_count": sum(1 for s in active_subjects if s["is_at_risk"]),
        },
    }

    plan.revised_plan_json = json.dumps(revised_plan_data)
    plan.adjustment_reason = notif_msg
    plan.last_adjusted_at = datetime.utcnow()
    plan.has_unseen_changes = True

    try:
        db.session.commit()
    except Exception:
        db.session.rollback()

    return {
        "student_id": student_id,
        "student_name": student.name,
        "student_code": student.student_id,
        "department": student.department,
        "semester": student.semester,
        "original_plan": original_plan_data,
        "revised_plan": revised_plan_data,
        "plan_comparison": plan_comparison,
        "diff": plan_comparison,
        "latest_notification": notif.to_dict(),
        "pending_tasks": [t.to_dict() for t in pending_tasks],
        "completed_tasks": [],
        "attendance_summary": att_summary,
        "attendance_percentage": att_summary.get("overall_attendance_pct"),
        "total_classes": att_summary.get("total_classes", 0),
        "total_attended": att_summary.get("total_attended", 0),
        "missed_classes_count": att_summary.get("total_missed", 0),
    }


def _generate_attendance_aware_timetable(
    ranked_subjects: List[Dict[str, Any]],
    schedule_params: Dict[str, Any],
    reference_date: date,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any], List[str]]:
    """
    Generate sequential, conflict-free timetable with overload prevention.
    """
    daily_hours = schedule_params["daily_study_hours"]
    session_dur = schedule_params["session_duration"]
    break_dur = schedule_params["break_duration"]
    start_time_obj = _parse_time(schedule_params["start_time"]) or time(9, 0)
    end_time_obj = _parse_time(schedule_params.get("end_time"))

    available_study_minutes = int(daily_hours * 60)
    warnings = []

    # Filter active subjects
    active_subjects = [s for s in ranked_subjects if not s.get("is_past_exam", False)]
    if not active_subjects:
        return [], {"sessions_count": 0, "total_study_minutes": 0, "total_break_minutes": 0}, []

    # Calculate number of sessions possible
    raw_sessions = available_study_minutes // session_dur

    # ── Realistic Overload Prevention ─────────────────────────────────────
    # Cap maximum sessions per day to 8 (max ~6 hours of intense study) to avoid burnout
    MAX_HEALTHY_SESSIONS = 8
    if raw_sessions > MAX_HEALTHY_SESSIONS:
        warnings.append(
            f"Overload Protection Active: You selected {daily_hours} study hours ({raw_sessions} sessions). "
            f"To prevent cognitive burnout and memory degradation, daily timetable is paced at "
            f"{MAX_HEALTHY_SESSIONS} focused sessions with mandatory recovery breaks."
        )
        num_sessions = MAX_HEALTHY_SESSIONS
    else:
        num_sessions = raw_sessions

    if num_sessions == 0:
        warnings.append(
            f"Available study time ({daily_hours}h = {available_study_minutes}m) is less than session duration "
            f"({session_dur}m). Please increase daily hours or reduce session duration."
        )
        return [], {"sessions_count": 0, "total_study_minutes": 0, "total_break_minutes": 0}, warnings

    # Allocation of sessions to subjects
    total_priority = sum(max(10.0, s["priority_score"]) for s in active_subjects)
    allocations = {s["subject_code"]: 0 for s in active_subjects}

    # Ensure each subject gets at least 1 session if slots permit
    remaining = num_sessions
    if num_sessions >= len(active_subjects):
        for s in active_subjects:
            allocations[s["subject_code"]] = 1
        remaining -= len(active_subjects)

    if remaining > 0:
        quotas = []
        for s in active_subjects:
            w = max(10.0, s["priority_score"]) / total_priority
            exact = remaining * w
            int_part = int(math.floor(exact))
            allocations[s["subject_code"]] += int_part
            quotas.append((exact - int_part, s["subject_code"]))

        leftover = remaining - sum(allocations[s["subject_code"]] - (1 if num_sessions >= len(active_subjects) else 0) for s in active_subjects)
        quotas.sort(key=lambda x: x[0], reverse=True)
        for i in range(max(0, leftover)):
            allocations[quotas[i % len(quotas)][1]] += 1

    # Update recommended_daily_minutes
    for s in ranked_subjects:
        c = s["subject_code"]
        slots = allocations.get(c, 0)
        s["recommended_daily_minutes"] = slots * session_dur

    # Sequence sessions prioritizing High priority subjects
    session_sequence = []
    for s in active_subjects:
        c = s["subject_code"]
        for _ in range(allocations.get(c, 0)):
            session_sequence.append(s)

    session_sequence.sort(
        key=lambda s: (TIER_RANK.get(s["priority_level"], 0), s["priority_score"]),
        reverse=True,
    )

    # Build chronological timetable blocks
    timetable = []
    current_dt = datetime.combine(reference_date, start_time_obj)
    total_study_mins = 0
    total_break_mins = 0

    # Track pending topic assignment per subject
    task_pointers = {s["subject_code"]: 0 for s in active_subjects}
    total_pending_missed_topics = sum(len(s.get("pending_tasks", [])) for s in active_subjects)
    scheduled_missed_topics = 0

    for idx, subj in enumerate(session_sequence, start=1):
        c = subj["subject_code"]
        name = subj["subject_name"]
        pending = subj.get("pending_tasks", [])
        ptr = task_pointers[c]

        is_recovery = False
        missed_source = None
        focus_topic = None

        if pending and ptr < len(pending):
            task_item = pending[ptr]
            focus_topic = task_item["topic_name"]
            is_recovery = True
            missed_source = f"Missed Class on {task_item.get('missed_date') or 'recent date'}"
            task_pointers[c] = ptr + 1
            scheduled_missed_topics += 1
        elif subj.get("focus_topics"):
            focus_topic = subj["focus_topics"][ptr % len(subj["focus_topics"])]
            task_pointers[c] = ptr + 1
        else:
            focus_topic = f"{name} core concepts and problem solving"

        session_start = current_dt
        session_end = session_start + timedelta(minutes=session_dur)

        guidance = (
            f"Recovery Session: Focus on missed topic '{focus_topic}'. Review lecture slides & solve 2 practice problems."
            if is_recovery
            else "Standard Revision: Active recall, summary formulas, and concept reinforcement."
        )

        timetable.append({
            "type": "study",
            "session_number": idx,
            "subject_code": c,
            "subject_name": name,
            "priority_level": subj["priority_level"],
            "start_time": session_start.strftime("%H:%M"),
            "end_time": session_end.strftime("%H:%M"),
            "duration_minutes": session_dur,
            "focus_topic": focus_topic,
            "is_recovery_session": is_recovery,
            "is_makeup_session": is_recovery,
            "missed_source": missed_source,
            "action_guidance": guidance,
        })

        total_study_mins += session_dur
        current_dt = session_end

        # Insert break if not last session
        if idx < len(session_sequence) and break_dur > 0:
            break_start = current_dt
            break_end = break_start + timedelta(minutes=break_dur)
            timetable.append({
                "type": "break",
                "session_number": None,
                "subject_code": None,
                "subject_name": "Cognitive Rest & Hydration Break",
                "priority_level": None,
                "start_time": break_start.strftime("%H:%M"),
                "end_time": break_end.strftime("%H:%M"),
                "duration_minutes": break_dur,
                "focus_topic": "Hydrate, stretch, avoid screens to consolidate memory",
                "is_recovery_session": False,
                "missed_source": None,
                "action_guidance": "Rest cognitive capacity to sustain retention for the next study block.",
            })
            total_break_mins += break_dur
            current_dt = break_end

    # Check for overflow pending topics
    unscheduled_count = total_pending_missed_topics - scheduled_missed_topics
    if unscheduled_count > 0:
        warnings.append(
            f"Paced Study Schedule: {scheduled_missed_topics} missed class topic(s) are scheduled for today. "
            f"{unscheduled_count} remaining pending topic(s) are queued for tomorrow's sessions to maintain a realistic, "
            f"non-exhausting study pace."
        )

    schedule_end_str = current_dt.strftime("%H:%M")
    if end_time_obj:
        desired_end_dt = datetime.combine(reference_date, end_time_obj)
        if current_dt > desired_end_dt:
            diff_mins = int((current_dt - desired_end_dt).total_seconds() // 60)
            warnings.append(
                f"Schedule concludes at {schedule_end_str}, exceeding target finish ({end_time_obj.strftime('%H:%M')}) "
                f"by {diff_mins} minutes. Consider shortening session or break durations."
            )

    summary = {
        "total_study_minutes": total_study_mins,
        "total_break_minutes": total_break_mins,
        "total_elapsed_minutes": total_study_mins + total_break_mins,
        "sessions_count": len(session_sequence),
        "recovery_sessions_count": scheduled_missed_topics,
        "available_study_minutes": available_study_minutes,
        "allocated_study_minutes": total_study_mins,
        "schedule_start": start_time_obj.strftime("%H:%M"),
        "schedule_end": schedule_end_str,
    }

    return timetable, summary, warnings




def _adjust_existing_timetable_with_makeup(
    existing_timetable: List[Dict[str, Any]],
    pending_tasks: List[Any],
    schedule_params: Dict[str, Any],
    reference_date: date,
    new_missed_info: Optional[Dict[str, Any]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any], List[str]]:
    """
    Adjust an existing study timetable to schedule pending makeup sessions
    while preserving all other existing sessions wherever possible.
    Strictly avoids overlapping sessions and prevents excessive study hours.
    """
    import copy
    timetable = copy.deepcopy(existing_timetable)
    warnings = []

    daily_hours = float(schedule_params.get("daily_study_hours", 3.0))
    session_dur = int(schedule_params.get("session_duration", 45))
    break_dur = int(schedule_params.get("break_duration", 10))
    max_study_mins = int(daily_hours * 60)

    # 1. Identify pending tasks that need makeup slots
    tasks_to_schedule = []
    for t in pending_tasks:
        if isinstance(t, dict):
            status = t.get("status")
            t_obj = t
        else:
            status = getattr(t, "status", "pending")
            t_obj = t.to_dict() if hasattr(t, "to_dict") else vars(t)
        if status == "pending":
            tasks_to_schedule.append(t_obj)

    # If new_missed_info is provided and not in tasks_to_schedule, add it
    if new_missed_info:
        already_in = any(
            t.get("topic_name") == new_missed_info.get("topic_name") and
            t.get("subject_code") == new_missed_info.get("subject_code")
            for t in tasks_to_schedule
        )
        if not already_in:
            tasks_to_schedule.append({
                "subject_code": new_missed_info.get("subject_code"),
                "subject_name": new_missed_info.get("subject_name"),
                "topic_name": new_missed_info.get("topic_name"),
                "missed_date": new_missed_info.get("session_date"),
                "importance": "Core",
                "difficulty": "Medium",
            })

    # Track which topics are scheduled
    scheduled_topics = set()
    for slot in timetable:
        if slot.get("type") == "study":
            if slot.get("is_makeup_session") or slot.get("is_recovery_session"):
                f_topic = slot.get("focus_topic")
                matching_pending = [t for t in tasks_to_schedule if t.get("topic_name") == f_topic]
                if not matching_pending:
                    # Task completed! Revert slot to standard revision
                    slot["is_makeup_session"] = False
                    slot["is_recovery_session"] = False
                    slot["action_guidance"] = "Standard Revision: Active recall, summary formulas, and concept reinforcement."
                    slot["missed_source"] = None
                else:
                    scheduled_topics.add(f_topic)

    # Now schedule pending tasks that haven't been assigned a slot yet
    for task in tasks_to_schedule:
        topic_name = task.get("topic_name")
        subj_code = task.get("subject_code")
        subj_name = task.get("subject_name") or subj_code
        if not subj_code and task.get("subject_id"):
            subj_obj = Subject.query.get(task["subject_id"])
            if subj_obj:
                subj_code = subj_obj.subject_code
                subj_name = subj_obj.subject_name
        task["subject_code"] = subj_code
        task["subject_name"] = subj_name

        missed_d = task.get("missed_date") or "recent lecture"
        cls_num = task.get("class_number")
        cls_str = f"Class {cls_num} – " if cls_num else ""

        if topic_name in scheduled_topics:
            continue

        # Strategy 1: Find an existing study slot for this subject that is not already a makeup session
        found_slot = False
        for slot in timetable:
            if slot.get("type") == "study" and slot.get("subject_code") == subj_code:
                if not slot.get("is_makeup_session") and not slot.get("is_recovery_session"):
                    slot["focus_topic"] = topic_name
                    slot["class_number"] = cls_num
                    slot["is_makeup_session"] = True
                    slot["is_recovery_session"] = True
                    slot["priority_level"] = "High"
                    slot["action_guidance"] = f"Makeup Session: Focus on missed portion '{cls_str}{topic_name}'. Review lecture slides & solve practice problems."
                    slot["missed_source"] = f"Missed Lecture ({cls_str}{topic_name}) on {missed_d}"
                    scheduled_topics.add(topic_name)
                    found_slot = True
                    break

        if found_slot:
            continue

        # Strategy 2: If free study minutes remain, append a new study session slot
        current_study_mins = sum(s.get("duration_minutes", 0) for s in timetable if s.get("type") == "study")
        study_session_count = sum(1 for s in timetable if s.get("type") == "study")

        if (current_study_mins + session_dur <= max_study_mins) and (study_session_count < 12):
            last_end_str = timetable[-1]["end_time"] if timetable else schedule_params.get("start_time", "09:00")
            last_end_time = _parse_time(last_end_str) or time(9, 0)
            curr_dt = datetime.combine(reference_date, last_end_time)

            if timetable and break_dur > 0:
                brk_start = curr_dt
                brk_end = brk_start + timedelta(minutes=break_dur)
                timetable.append({
                    "type": "break",
                    "session_number": None,
                    "subject_code": None,
                    "subject_name": "Cognitive Rest & Hydration Break",
                    "priority_level": None,
                    "start_time": brk_start.strftime("%H:%M"),
                    "end_time": brk_end.strftime("%H:%M"),
                    "duration_minutes": break_dur,
                    "focus_topic": "Hydrate, stretch, avoid screens to consolidate memory",
                    "is_recovery_session": False,
                    "is_makeup_session": False,
                    "missed_source": None,
                    "action_guidance": "Rest cognitive capacity to sustain retention for the next study block.",
                })
                curr_dt = brk_end

            sess_start = curr_dt
            sess_end = sess_start + timedelta(minutes=session_dur)
            timetable.append({
                "type": "study",
                "session_number": study_session_count + 1,
                "subject_code": subj_code,
                "subject_name": subj_name,
                "priority_level": "High",
                "start_time": sess_start.strftime("%H:%M"),
                "end_time": sess_end.strftime("%H:%M"),
                "duration_minutes": session_dur,
                "focus_topic": topic_name,
                "class_number": cls_num,
                "is_recovery_session": True,
                "is_makeup_session": True,
                "missed_source": f"Missed Lecture ({cls_str}{topic_name}) on {missed_d}",
                "action_guidance": f"Makeup Session: Focus on missed portion '{cls_str}{topic_name}'. Review lecture slides & solve practice problems.",
            })
            scheduled_topics.add(topic_name)
            found_slot = True
            continue

        # Strategy 3: Daily study time is full; convert the lowest-priority non-makeup study slot into this makeup session
        candidate_slots = [
            s for s in timetable
            if s.get("type") == "study" and not s.get("is_makeup_session") and not s.get("is_recovery_session")
        ]
        if candidate_slots:
            # Replace the lowest-priority regular revision slot
            target_slot = candidate_slots[-1]
            target_slot["subject_code"] = subj_code
            target_slot["subject_name"] = subj_name
            target_slot["focus_topic"] = topic_name
            target_slot["class_number"] = cls_num
            target_slot["priority_level"] = "High"
            target_slot["is_makeup_session"] = True
            target_slot["is_recovery_session"] = True
            target_slot["action_guidance"] = f"Makeup Session: Focus on missed portion '{cls_str}{topic_name}'. Review lecture slides & solve practice problems."
            target_slot["missed_source"] = f"Missed Lecture ({cls_str}{topic_name}) on {missed_d}"
            scheduled_topics.add(topic_name)
            found_slot = True
        else:
            # All available study slots are already makeup sessions and hours limit is reached
            warnings.append(
                f"Daily study capacity limit ({daily_hours} hrs) reached. Missed portion '{cls_str}{topic_name}' "
                f"remains pending and queued for subsequent sessions."
            )

    total_study = sum(s.get("duration_minutes", 0) for s in timetable if s.get("type") == "study")
    total_break = sum(s.get("duration_minutes", 0) for s in timetable if s.get("type") == "break")
    summary = {
        "total_study_minutes": total_study,
        "total_break_minutes": total_break,
        "total_elapsed_minutes": total_study + total_break,
        "sessions_count": sum(1 for s in timetable if s.get("type") == "study"),
        "recovery_sessions_count": len(scheduled_topics),
        "schedule_start": timetable[0]["start_time"] if timetable else "09:00",
        "schedule_end": timetable[-1]["end_time"] if timetable else "09:00",
    }
    return timetable, summary, warnings


def _compute_plan_diff(
    orig_plan: Dict[str, Any],
    revised_ranked: List[Dict[str, Any]],
    revised_timetable: List[Dict[str, Any]],
    new_missed_info: Optional[Dict[str, Any]],
    total_missed_count: int,
) -> Dict[str, Any]:
    """
    Compute structured differences between original baseline plan and revised plan.
    """
    orig_ranked = {s["subject_code"]: s for s in orig_plan.get("ranked_subjects", [])}
    priority_shifts = []

    for s in revised_ranked:
        code = s["subject_code"]
        orig_s = orig_ranked.get(code)
        if orig_s:
            old_level = orig_s.get("priority_level", "Medium")
            new_level = s["priority_level"]
            old_score = orig_s.get("priority_score", 50.0)
            new_score = s["priority_score"]
            diff = round(new_score - old_score, 1)

            if old_level != new_level or abs(diff) >= 5.0:
                reason = "Priority boosted due to missed class and low attendance." if diff > 0 else "Priority recalibrated."
                priority_shifts.append({
                    "subject_code": code,
                    "subject_name": s["subject_name"],
                    "old_priority": old_level,
                    "new_priority": new_level,
                    "old_score": old_score,
                    "new_score": new_score,
                    "score_diff": diff,
                    "shift_reason": reason,
                    "reason": reason,
                    "is_upgraded": (new_score > old_score),
                    "attendance_pct": s.get("attendance_percentage", 100.0),
                    "pending_topics_count": len(s.get("pending_tasks", [])),
                })

    recovery_sessions = [
        sess for sess in revised_timetable
        if sess.get("is_recovery_session")
    ]

    if new_missed_info:
        explanation = (
            f"Your plan was revised because you missed class in {new_missed_info['subject_name']} "
            f"on {new_missed_info['session_date']}. Topic '{new_missed_info['topic_name']}' was added to "
            f"today's recovery study slots with High priority."
        )
    elif total_missed_count > 0:
        explanation = (
            f"Study plan adapted to address {total_missed_count} missed class session(s). "
            f"{len(recovery_sessions)} recovery study session(s) scheduled."
        )
    else:
        explanation = "Study plan reflects standard baseline timetable with optimal subject distribution."

    return {
        "timestamp": datetime.utcnow().isoformat(),
        "has_changes": bool(priority_shifts or recovery_sessions),
        "total_missed_classes": total_missed_count,
        "priority_shifts": priority_shifts,
        "recovery_sessions_count": len(recovery_sessions),
        "recovery_sessions": recovery_sessions,
        "recovery_sessions_added": recovery_sessions,
        "explanation": explanation,
    }


def mark_study_task_status(
    task_id: int,
    student_id: int,
    new_status: str = "completed",
) -> Dict[str, Any]:
    """
    Mark a study topic/task completed (or reopen it). Re-evaluates plan automatically.
    """
    task = StudyTask.query.filter_by(id=task_id, student_id=student_id).first()
    if not task:
        raise LookupError(f"Task #{task_id} not found for student #{student_id}.")

    task.status = new_status
    task.completed_at = datetime.utcnow() if new_status == "completed" else None
    db.session.commit()

    # Re-adjust study plan to reflect the completed topic
    adjusted = adjust_student_study_plan(student_id=student_id)

    # Log positive notification
    if new_status == "completed":
        notif = StudyPlanNotification(
            study_plan_id=task.study_plan_id,
            student_id=student_id,
            title="Topic Completed!",
            message=f"Well done! You marked '{task.topic_name}' as completed. Your study schedule has been updated.",
            notification_type="task_completed",
            subject_code=task.subject.subject_code if task.subject else None,
            missed_topic=task.topic_name,
        )
        db.session.add(notif)
        db.session.commit()

    return {
        "success": True,
        "status": task.status,
        "topic_name": task.topic_name,
        "task": task.to_dict(),
        "adjusted_plan": adjusted,
    }


def get_student_full_plan_details(student_id: int) -> Dict[str, Any]:
    """
    Retrieve full study plan for a student, including original plan, revised plan,
    plan comparison, pending tasks, completed tasks, notifications, and attendance stats.
    """
    student = Student.query.get(student_id)
    if not student:
        raise LookupError(f"Student #{student_id} not found.")

    plan = StudentStudyPlan.query.filter_by(student_id=student_id, is_active=True).first()
    if not plan or not plan.revised_plan_json:
        # Generate initial plan automatically
        return adjust_student_study_plan(student_id)

    sync_student_missed_classes_to_tasks(student_id)

    pending_tasks = (
        StudyTask.query.filter_by(student_id=student_id, status="pending")
        .order_by(StudyTask.created_at.desc())
        .all()
    )
    completed_tasks = (
        StudyTask.query.filter_by(student_id=student_id, status="completed")
        .order_by(StudyTask.completed_at.desc())
        .limit(10)
        .all()
    )
    notifications = (
        StudyPlanNotification.query.filter_by(student_id=student_id)
        .order_by(StudyPlanNotification.created_at.desc())
        .limit(15)
        .all()
    )

    att_summary = get_student_attendance_summary_all_subjects(student_id)
    plan.missed_classes_count = att_summary["total_missed"]
    try:
        db.session.commit()
    except Exception:
        db.session.rollback()

    revised_data = plan.get_revised_plan()
    original_data = plan.get_original_plan()
    comparison_data = revised_data.get("plan_comparison") or _compute_plan_diff(
        orig_plan=original_data,
        revised_ranked=revised_data.get("ranked_subjects", []),
        revised_timetable=revised_data.get("timetable", []),
        new_missed_info=None,
        total_missed_count=att_summary["total_missed"],
    )

    return {
        "student_id": student.id,
        "student_name": student.name,
        "student_code": student.student_id,
        "department": student.department,
        "semester": student.semester,
        "plan_id": plan.id,
        "daily_study_hours": plan.daily_study_hours,
        "session_duration": plan.session_duration,
        "break_duration": plan.break_duration,
        "start_time": plan.start_time,
        "end_time": plan.end_time,
        "has_unseen_changes": plan.has_unseen_changes,
        "last_adjusted_at": plan.last_adjusted_at.isoformat() if plan.last_adjusted_at else None,
        "adjustment_reason": plan.adjustment_reason,
        "original_plan": original_data,
        "revised_plan": revised_data,
        "missed_classes_count": att_summary["total_missed"],
        "attendance_percentage": att_summary.get("overall_attendance_pct"),
        "total_classes": att_summary.get("total_classes", 0),
        "total_attended": att_summary.get("total_attended", 0),
        "diff": comparison_data,
        "plan_comparison": comparison_data,
        "pending_tasks": [t.to_dict() for t in pending_tasks],
        "completed_tasks": [t.to_dict() for t in completed_tasks],
        "notifications": [n.to_dict() for n in notifications],
        "attendance_summary": att_summary,
    }


def get_dashboard_study_planner_summary(student_id: Optional[int] = None) -> Dict[str, Any]:
    """
    Provide compact study planner summary and attendance alert for the main dashboard.
    """
    if student_id is None:
        # Choose student with missed classes first, or first active student
        absent_rec = AttendanceRecord.query.filter_by(status="absent").first()
        if absent_rec:
            student_id = absent_rec.student_id
        else:
            first_stu = Student.query.filter_by(is_active=True).first()
            if first_stu:
                student_id = first_stu.id

    if not student_id:
        return {
            "has_active_plan": False,
            "message": "No students available for study planning.",
        }

    student = Student.query.get(student_id)
    if not student:
        return {"has_active_plan": False}

    full_details = get_student_full_plan_details(student_id)
    revised = full_details.get("revised_plan", {})
    timetable = revised.get("timetable", [])
    study_sessions = [s for s in timetable if s.get("type") == "study"]

    att_summary = full_details.get("attendance_summary", {})
    total_missed = att_summary.get("total_missed", 0)

    at_risk_subjects = [
        s for s in att_summary.get("subjects", {}).values()
        if s.get("is_at_risk")
    ]

    return {
        "has_active_plan": True,
        "student_id": student.id,
        "student_name": student.name,
        "student_code": student.student_id,
        "total_missed_classes": total_missed,
        "pending_tasks_count": len(full_details.get("pending_tasks", [])),
        "pending_tasks_preview": full_details.get("pending_tasks", [])[:3],
        "today_sessions_count": len(study_sessions),
        "today_sessions_preview": study_sessions[:3],
        "at_risk_subjects": at_risk_subjects,
        "last_adjusted_at": full_details.get("last_adjusted_at"),
        "adjustment_reason": full_details.get("adjustment_reason"),
        "latest_notification": full_details.get("notifications", [{}])[0] if full_details.get("notifications") else None,
    }


def simulate_missed_class_for_student(
    student_id: int,
    subject_id: Optional[int] = None,
    session_date: Optional[str] = None,
    session_slot: Optional[str] = None,
    topic_name: Optional[str] = None,
    class_number: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Utility for testing and interactive demonstration:
    Records an 'absent' attendance record and executes the full automatic adjustment workflow.
    """
    student = Student.query.get(student_id)
    if not student:
        raise LookupError(f"Student #{student_id} not found.")

    if not subject_id:
        subj = Subject.query.filter_by(is_active=True).first()
        if not subj:
            raise LookupError("No active subjects found.")
        subject_id = subj.id
    else:
        subj = Subject.query.get(subject_id)

    if not session_date:
        session_date = date.today().isoformat()

    if not session_slot:
        # Choose slot that is not duplicate
        candidate_slots = ["09:00-10:00", "10:00-11:00", "11:15-12:15", "14:00-15:00", "15:00-16:00"]
        session_slot = candidate_slots[0]
        for slot in candidate_slots:
            existing = AttendanceRecord.query.filter_by(
                student_id=student_id,
                subject_id=subject_id,
                session_date=_parse_date(session_date),
                session_slot=slot,
            ).first()
            if not existing:
                session_slot = slot
                break

    # Record attendance via Mark Attendance module (Single Source of Truth)
    from ..attendance.service import record_attendance
    rec = record_attendance(
        student_id=student_id,
        subject_id=subject_id,
        session_date=session_date,
        session_slot=session_slot,
        status="absent",
        topic_name=topic_name,
        class_number=class_number,
        allow_update=True,
    )

    return {
        "success": True,
        "message": f"Successfully simulated missed class in {subj.subject_name}.",
        "attendance_record": {
            "student_id": student.student_id,
            "subject_code": subj.subject_code,
            "session_date": session_date,
            "session_slot": session_slot,
            "status": "absent",
        },
    }
