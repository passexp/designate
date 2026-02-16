# Qualtrics Integration API Design

> **⚠️ IMPLEMENTATION STATUS**: This document describes proposed API endpoints for Qualtrics integration. These endpoints are **NOT currently implemented** in the main PASSEXP backend. This is a design specification for future development.

This document outlines the API structure needed to integrate the PASSEXP Double Thompson Sampling system with Qualtrics surveys for pairwise treatment comparisons.

## Overview

The Double Thompson Sampling (DTS) model is designed for pairwise comparisons where participants choose between two treatments. This is ideal for Qualtrics scenarios where participants are shown two options and asked to select their preference.

## API Endpoints for Qualtrics Integration

### 1. Initialize Participant Session

**Endpoint:** `POST /qualtrics/participant/initialize`

**Purpose:** Initialize a new participant session and get their first treatment pair to compare.

**Request Body:**
```json
{
  "participant_id": "P123456",
  "session_id": "QS_abc123def456", 
  "study_id": "DTS_Study_2025",
  "covariates": {
    "age": "25",
    "gender": "female",
    "education": "bachelor",
    "experience_level": "intermediate"
  }
}
```

**Response:**
```json
{
  "status": "success",
  "participant_id": "P123456",
  "session_id": "QS_abc123def456",
  "comparison": {
    "treatment_a": "Option_1",
    "treatment_b": "Option_2",
    "comparison_id": "comp_001"
  },
  "metadata": {
    "model_version": "dts_v20250823T210000",
    "total_treatments": 4
  }
}
```

### 2. Submit Comparison Result

**Endpoint:** `POST /qualtrics/participant/comparison`

**Purpose:** Submit the result of a pairwise comparison and optionally get the next comparison.

**Request Body:**
```json
{
  "participant_id": "P123456",
  "session_id": "QS_abc123def456",
  "comparison_id": "comp_001",
  "treatment_a": "Option_1",
  "treatment_b": "Option_2", 
  "winner": "Option_1",
  "confidence": 7,
  "response_time_ms": 3450,
  "request_next": true
}
```

**Response (if request_next=true):**
```json
{
  "status": "success",
  "comparison_recorded": true,
  "next_comparison": {
    "treatment_a": "Option_1", 
    "treatment_b": "Option_3",
    "comparison_id": "comp_002"
  },
  "session_progress": {
    "comparisons_completed": 1,
    "estimated_remaining": 3
  }
}
```

**Response (if request_next=false or session complete):**
```json
{
  "status": "success",
  "comparison_recorded": true,
  "next_comparison": null,
  "session_complete": true,
  "final_ranking": ["Option_1", "Option_2", "Option_3", "Option_4"]
}
```

### 3. Get Current Session Status

**Endpoint:** `GET /qualtrics/participant/{participant_id}/status`

**Purpose:** Check the current status of a participant's session (for error recovery).

**Response:**
```json
{
  "participant_id": "P123456",
  "session_id": "QS_abc123def456",
  "status": "active",
  "comparisons_completed": 2,
  "current_comparison": {
    "treatment_a": "Option_2",
    "treatment_b": "Option_4", 
    "comparison_id": "comp_003"
  },
  "model_info": {
    "version": "dts_v20250823T210000",
    "algorithm": "DoubleThompsonSampling"
  }
}
```

### 4. Complete Session

**Endpoint:** `POST /qualtrics/participant/complete`

**Purpose:** Mark a participant session as complete and get final results.

**Request Body:**
```json
{
  "participant_id": "P123456", 
  "session_id": "QS_abc123def456",
  "completion_status": "completed",
  "additional_data": {
    "survey_duration_ms": 180000,
    "final_satisfaction": 8
  }
}
```

**Response:**
```json
{
  "status": "success",
  "participant_id": "P123456",
  "session_summary": {
    "total_comparisons": 6,
    "session_duration_ms": 180000,
    "final_ranking": ["Option_1", "Option_2", "Option_3", "Option_4"],
    "model_confidence": 0.85
  },
  "data_recorded": true
}
```

## Qualtrics Implementation Notes

### Survey Flow Integration

1. **Survey Start:** Call `/qualtrics/participant/initialize` with participant info
2. **Comparison Loop:** 
   - Display the two treatments from the API response
   - Collect participant choice + confidence + timing
   - Call `/qualtrics/participant/comparison` with results
   - Repeat until `next_comparison` is null
3. **Survey End:** Call `/qualtrics/participant/complete`

### JavaScript Implementation Example

```javascript
// Qualtrics embedded data and JavaScript
Qualtrics.SurveyEngine.addOnload(function() {
    // Initialize participant session
    var participantId = "${e://Field/ResponseID}";
    var apiBase = "https://your-passexp-api.com";
    
    // Store session data
    window.dtsSession = {
        participantId: participantId,
        sessionId: null,
        currentComparison: null
    };
    
    // Initialize session
    fetch(apiBase + "/qualtrics/participant/initialize", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({
            participant_id: participantId,
            session_id: "QS_" + Date.now(),
            study_id: "${e://Field/StudyID}",
            covariates: {
                age: "${q://QID1/ChoiceTextEntryValue}",
                gender: "${q://QID2/SelectedChoicesRecode}"
            }
        })
    })
    .then(response => response.json())
    .then(data => {
        window.dtsSession.sessionId = data.session_id;
        window.dtsSession.currentComparison = data.comparison;
        
        // Update question with treatment options
        showComparison(data.comparison);
    });
});

function showComparison(comparison) {
    // Update Qualtrics question with the two treatments
    var questionElement = jQuery("#" + this.questionId);
    questionElement.find(".treatment-a").text(comparison.treatment_a);
    questionElement.find(".treatment-b").text(comparison.treatment_b);
}

function submitChoice(winner) {
    var session = window.dtsSession;
    
    fetch(apiBase + "/qualtrics/participant/comparison", {
        method: "POST", 
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({
            participant_id: session.participantId,
            session_id: session.sessionId,
            comparison_id: session.currentComparison.comparison_id,
            treatment_a: session.currentComparison.treatment_a,
            treatment_b: session.currentComparison.treatment_b,
            winner: winner,
            confidence: getConfidenceRating(),
            response_time_ms: getResponseTime(),
            request_next: true
        })
    })
    .then(response => response.json())
    .then(data => {
        if (data.next_comparison) {
            // Show next comparison
            session.currentComparison = data.next_comparison;
            showComparison(data.next_comparison);
        } else {
            // Session complete, proceed to next Qualtrics page
            completeSession();
        }
    });
}
```

### Database Schema Extensions

To support Qualtrics integration, extend the `participants` table:

```sql
ALTER TABLE participants ADD COLUMN session_id TEXT;
ALTER TABLE participants ADD COLUMN study_id TEXT;
ALTER TABLE participants ADD COLUMN comparison_id TEXT;
ALTER TABLE participants ADD COLUMN confidence INTEGER;
ALTER TABLE participants ADD COLUMN response_time_ms INTEGER;
ALTER TABLE participants ADD COLUMN completion_status TEXT;
```

## Error Handling

- **Network failures:** Implement retry logic with exponential backoff
- **Invalid responses:** Return clear error messages with recovery suggestions  
- **Session recovery:** Use `/participant/{id}/status` to resume interrupted sessions
- **Validation errors:** Validate all inputs and return specific error messages

## Security Considerations

- **Rate limiting:** Implement per-participant and per-IP rate limits
- **Input validation:** Sanitize all participant inputs
- **Session management:** Use secure session tokens and timeouts
- **CORS:** Configure appropriate CORS headers for Qualtrics domains
- **Audit logging:** Log all API calls for debugging and analysis