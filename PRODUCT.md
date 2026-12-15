# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Stack

Python FastAPI backend with a React, TypeScript, and Vite client, continuing the implementation stack in the project handoff.

## Users

Candidates preparing for a specific target role and job description.

## Product Purpose

The platform runs personalized mock interviews based on a candidate's resume, skills, experience, and target role. It helps candidates understand both their subject knowledge and how effectively they communicate it in an interview.

## Positioning

The interview adapts follow-up questions to the candidate's responses and resume, across HR, technical, and behavioral rounds, rather than following a fixed questionnaire.

## Operating Context

Candidates upload a resume and provide a target role and job description, complete a text or voice interview, then review a performance report with actionable coaching.

## Capabilities and Constraints

Resume analysis covers technical skills, projects, work experience, and areas of expertise. Reports assess technical knowledge, communication, problem-solving, confidence and delivery, and areas for improvement. Voice interviews use the supplied Voice Gateway v1 service instructions. LLM assistance is optional; the app includes a local deterministic fallback.

## Evidence on Hand

The product brief and Voice Gateway integration instructions are supplied in `CONNECTING_AGENTS.md`. No customer research, testimonials, or measured product outcomes were supplied; the interface must not imply otherwise.

## Product Principles

- Ground questions in the candidate's actual resume and target role.
- Adapt follow-ups to the candidate's most recent answer.
- Make assessment feedback specific, evidence-based, and actionable.
- Support voice and text interview workflows.
