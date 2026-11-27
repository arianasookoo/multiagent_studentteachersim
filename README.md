# Tutor Student Simulation

A multi-agent simulation where a tutor teaches topics to three students with different levels of understanding, and an critic diagnoses the student mistakes using expert-labeled misconceptions and feeds that diagnosis back to the tutor

> CMPSC 448 Final Project |
> Team leader: Ariana Sookoo | Members: Raj Mamidala, Aditya Raj

## Agents
 
| Agent | Role | Information available |
|---|---|---|
| **Tutor** | Patient teacher who adapts explanations to the whole group of student | Topic notes, student answers and reasoning, critic feedback. No test questions. |
| **Student 1** | Weak on prerequisites; holds 2 - 3 misconceptions | Only what the tutor says. No answer keys or test questions. |
| **Student 2** | Knows the prerequisites; holds 1 misconception | Only what the tutor says. No answer keys or test questions. |
| **Student 3** | Solid understanding; asks for deeper explanations | Only what the tutor says. No answer keys or test questions. |
| **Critic** | Identifies the misconception behind each student and advises the tutor | Practice questions, answer keys, Eedi misconception labels. No test questions. |

