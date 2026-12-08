# -*- coding: utf-8 -*-
"""
Template Generator for AtomGrade Structured Rubric Atoms (Excel Format).
Creates the official AtomGrade_Rubric_Template.xlsx perfectly matching the STEM exam benchmark.
"""

import os
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

def generate_rubric_template(output_path=r"d:\LLMExam\web_app\sample_data\AtomGrade_Rubric_Template.xlsx"):
    wb = openpyxl.Workbook()
    
    # -------------------------------------------------------------
    # Sheet 1: Rubric_Atoms (Core Grading Rules)
    # -------------------------------------------------------------
    ws1 = wb.active
    ws1.title = "Rubric_Atoms"
    
    headers_ws1 = [
        "Question_ID",
        "Question_Title",
        "Atom_ID",
        "Atom_Description",
        "Max_Points",
        "Rule_Type",
        "Prerequisite_Atom_IDs",
        "Canonical_Answer",
        "Acceptable_Alternatives",
        "Deduction_Condition"
    ]
    ws1.append(headers_ws1)
    
    sample_atoms = [
        # Q1: Analytical Derivation -- Trajectory Tracking & PID (20 pts)
        ["Q1", "Analytical Derivation: Error Equation", "ATOM_Q1_01", "Derive closed-loop error equation e(t) = r(t) - y(t)", 5.0, "BINARY", "None", "e(t) = r(t) - y(t)", "E(s) = R(s) - Y(s); e = r - y", "Sign inversion e(t) = y(t) - r(t) (-2.5)"],
        ["Q1", "Analytical Derivation: PID Formula", "ATOM_Q1_02", "Complete continuous or Laplace PID control law with P, I, D actions", 10.0, "CONTINUOUS", "ATOM_Q1_01", "u(t) = K_p * e(t) + K_i * int_0^t e(tau) dtau + K_d * de(t)/dt", "U(s) = (K_p + K_i/s + K_d*s)*E(s); u = Kp*e + Ki*integral + Kd*de/dt", "Missing derivative term (-4.0); missing integral term (-4.0)"],
        ["Q1", "Analytical Derivation: Gain Interpretation", "ATOM_Q1_03", "Explains physical effects of gains: Kp (proportional), Ki (eliminates ess offset), Kd (dampens overshoot)", 5.0, "CONTINUOUS", "None", "Kp proportional response, Ki eliminates steady-state offset, Kd dampens transient overshoot", "Ki removes offset, Kd reduces overshoot, Kp increases response speed", "Vague explanation without citing steady-state offset or overshoot (-2.5)"],
        
        # Q2: Algorithmic Code -- Anti-Windup Clamping (20 pts)
        ["Q2", "Algorithmic Code: Clamping Thresholds", "ATOM_Q2_01", "Computes raw control demand raw_u and compares against saturation limits u_max and u_min", 5.0, "BINARY", "None", "if raw_u > u_max: ... elif raw_u < u_min: ...", "if u > u_max: u = u_max; if u < u_min: u = u_min", "Missing lower bound clamping (-2.5)"],
        ["Q2", "Algorithmic Code: Conditional Integration Freeze", "ATOM_Q2_02", "Freezes integral accumulator when saturated; updates integral_accum += e * dt ONLY inside linear bounds", 10.0, "CONTINUOUS", "ATOM_Q2_01", "integral_accum += e * dt in else block; freeze when saturated", "conditional integration: do not accumulate when saturated; clamp integral", "Continuing integral accumulation during saturation (-5.0)"],
        ["Q2", "Algorithmic Code: Safe Tuple Return", "ATOM_Q2_03", "Safely returns clamped output signal and updated accumulator state tuple", 5.0, "BINARY", "None", "return u_clamped, integral_accum", "return saturated_u, accum", "Syntax error or missing return tuple (-2.5)"],
        
        # Q3: Process Diagram -- Obstacle Avoidance Loop (20 pts)
        ["Q3", "Process Diagram: Sensor & Decision Nodes", "ATOM_Q3_01", "Includes Sensor Read (S1), Obstacle Detection Decision Diamond (S2), and Actuator Output (S6)", 5.0, "BINARY", "None", "S1 Sensors, S2 Obstacle Check, S6 Motors/Actuator", "Sensors, Decision Diamond, Actuator Drive", "Missing obstacle decision branch (-2.5)"],
        ["Q3", "Process Diagram: Closed-Loop Topological Feedback", "ATOM_Q3_02", "Contains directed feedback path cycling back to Sensor Input (closed feedback loop)", 10.0, "BINARY", "ATOM_Q3_01", "Feedback loop cycles to S1; directed edge from Actuator back to Sensors", "<-- [Feedback Loop Cycles to S1]; closed loop directed path", "Open loop / missing return feedback edge (-10.0)"],
        ["Q3", "Process Diagram: PID Computation Block", "ATOM_Q3_03", "Identifies dedicated PID calculation stage before motor PWM drive", 5.0, "BINARY", "None", "S5 PID Calc -> S6 PWM Motors", "PID controller node between sensor and actuator", "Omission of control computation stage (-2.5)"],
        
        # Q4: Conceptual Essay -- Integral Windup Dynamics (20 pts)
        ["Q4", "Conceptual Essay: Saturation Mechanism", "ATOM_Q4_01", "Explains that physical actuator saturation prevents executing demanded control effort", 5.0, "CONTINUOUS", "None", "Actuator saturation prevents control demand execution; persistent error accumulates", "Physical limits clamp actuator output while error remains non-zero", "Vague mention of high motor speed without saturation explanation (-2.5)"],
        ["Q4", "Conceptual Essay: Lag & Overshoot Dynamics", "ATOM_Q4_02", "Explains how excessive accumulated integral charge causes prolonged lag and severe overshoot upon setpoint arrival", 10.0, "CONTINUOUS", "ATOM_Q4_01", "Persistent error causes integral to wind up to extreme values; remains saturated while discharging, causing severe overshoot and lag", "Accumulator cannot discharge instantaneously, causing significant overshoot", "Omitting explanation of discharge delay (-5.0)"],
        ["Q4", "Conceptual Essay: Anti-Windup Countermeasures", "ATOM_Q4_03", "Proposes anti-windup countermeasures: conditional integration (clamping) or back-calculation tracking", 5.0, "CONTINUOUS", "None", "Conditional integration freezes accumulator; back-calculation anti-windup", "Anti-windup clamping, back-calculation, integrator reset", "Suggesting manual operator intervention instead of algorithmic anti-windup (-3.0)"],
        
        # Q5: Empirical Plot & Step Response Landmark Analysis (20 pts)
        ["Q5", "Empirical Plot: Rise Time Metric", "ATOM_Q5_01", "Identifies Rise Time Tr as 10% to 90% transition (approx 0.8s)", 5.0, "BINARY", "None", "Rise Time Tr: 10%-90% rise (0.8s)", "Tr: 0.8s; 10 to 90 percent transition", "Confusing Rise Time with Settling Time (-3.0)"],
        ["Q5", "Empirical Plot: Peak Overshoot Metric", "ATOM_Q5_02", "Calculates Peak Overshoot Mp (approx 18% above setpoint)", 5.0, "BINARY", "None", "Peak Overshoot Mp: 18% above setpoint", "Mp = 18%; maximum peak percentage", "Calculation arithmetic error (-2.5)"],
        ["Q5", "Empirical Plot: Settling Time Metric", "ATOM_Q5_03", "Calculates Settling Time Ts to within 2% steady-state error band (approx 2.4s)", 5.0, "BINARY", "None", "Settling Time Ts: 2.4s to 2% band", "Ts = 2.4s within 2% envelope", "Using 5% band instead of specified 2% band (-2.0)"],
        ["Q5", "Empirical Plot: Steady-State Offset", "ATOM_Q5_04", "Determines steady-state error ess = 0 (perfect setpoint tracking due to integral action)", 5.0, "BINARY", "None", "Steady-state error ess = 0", "ess = 0; zero steady-state error", "Reporting non-zero steady state offset (-3.0)"]
    ]
    
    for row in sample_atoms:
        ws1.append(row)
        
    # -------------------------------------------------------------
    # Sheet 2: Exam_Metadata
    # -------------------------------------------------------------
    ws2 = wb.create_sheet(title="Exam_Metadata")
    ws2.append(["Parameter", "Value", "Description"])
    meta_rows = [
        ["Course_Code", "CS-415", "Academic course code identifier"],
        ["Course_Name", "Autonomous Cyber-Physical Systems & Feedback Control", "Full course title"],
        ["Exam_Title", "Midterm Comprehensive Examination", "Examination title"],
        ["Total_Max_Points", "100.0", "Total sum of all atomic rubric points"],
        ["Passing_Score", "60.0", "Minimum points required to pass (60%)"],
        ["Academic_Term", "Fall 2026", "Semester / Year"],
        ["Instructor_Name", "Prof. Antigravity AI", "Lead instructor / grading coordinator"]
    ]
    for r in meta_rows:
        ws2.append(r)
        
    # -------------------------------------------------------------
    # Sheet 3: Guide_and_Instructions
    # -------------------------------------------------------------
    ws3 = wb.create_sheet(title="Guide_and_Instructions")
    ws3.append(["AtomGrade Structured Rubric Template Guide", ""])
    guide_lines = [
        ["Column Name", "Instructions for Instructors"],
        ["Question_ID", "Question tag (e.g. Q1, Q2, Q3). Groups related atoms under one question."],
        ["Question_Title", "Human-readable label for the question topic."],
        ["Atom_ID", "Unique identifier for this atomic criterion (e.g. ATOM_Q1_01)."],
        ["Atom_Description", "Clear, concise requirement describing the specific demonstrable skill."],
        ["Max_Points", "Points awarded if the student fully satisfies this atom."],
        ["Rule_Type", "BINARY (all-or-nothing), CONTINUOUS (partial credit allowed), or DEDUCTIVE (error penalties)."],
        ["Prerequisite_Atom_IDs", "Atom ID that MUST be awarded points before this atom can receive credit. Use 'None' if independent."],
        ["Canonical_Answer", "Gold-standard solution, equation, or keyword cluster."],
        ["Acceptable_Alternatives", "Semicolon-separated acceptable variations, Laplace transforms, or alternate notations."],
        ["Deduction_Condition", "Typical student failure mode and exact penalty to apply."]
    ]
    for gl in guide_lines:
        ws3.append(gl)

    # -------------------------------------------------------------
    # Styling and Auto-sizing
    # -------------------------------------------------------------
    header_font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    header_fill = PatternFill(start_color="1F497D", end_color="1F497D", fill_type="solid")
    border_thin = Border(
        left=Side(style='thin', color='D9D9D9'),
        right=Side(style='thin', color='D9D9D9'),
        top=Side(style='thin', color='D9D9D9'),
        bottom=Side(style='thin', color='D9D9D9')
    )
    
    for ws in [ws1, ws2, ws3]:
        for cell in ws[1]:
            cell.font = header_font
            cell.fill = header_fill
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            
        for row in ws.iter_rows(min_row=2, max_row=ws.max_row, min_col=1, max_col=ws.max_column):
            for cell in row:
                cell.border = border_thin
                cell.alignment = Alignment(vertical="top", wrap_text=True)
                
        for col in ws.columns:
            max_len = 0
            col_letter = get_column_letter(col[0].column)
            for cell in col:
                val_str = str(cell.value or '')
                if '\n' in val_str:
                    val_str = max(val_str.split('\n'), key=len)
                if len(val_str) > max_len:
                    max_len = len(val_str)
            ws.column_dimensions[col_letter].width = min(max(max_len + 3, 12), 40)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    wb.save(output_path)
    print(f"Generated official template at: {output_path}")
    return output_path

if __name__ == "__main__":
    generate_rubric_template()
