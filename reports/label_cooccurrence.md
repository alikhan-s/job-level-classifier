# Co-occurrence of level categories in job_types

Over 6790 unique postings. Each job_types string is categorized by src/labels.py; the label rule (student > conflict > entry > experienced > none) is unchanged, this report only counts.

## Where the ENTRY strings go

| quantity | count |
|---|---|
| ENTRY strings in all job_types lists | 517 |
| postings with at least one ENTRY string | 470 |
| &nbsp;&nbsp;of which also STUDENT -> label student | 165 |
| &nbsp;&nbsp;of which also EXPERIENCED (no STUDENT) -> label conflict | 0 |
| &nbsp;&nbsp;label entry | 305 |

Posting counts per ENTRY string (a posting can contain several): berufseinstieg 290, entry 163, traineeship 31, trainee-programm 26, trainee 6

## Co-occurrence table

| combination | postings | label of these postings |
|---|---|---|
| ENTRY + STUDENT | 165 | {'student': 165} |
| EXPERIENCED + STUDENT | 18 | {'student': 18} |
| ENTRY + EXPERIENCED (conflict, no STUDENT) | 0 | - |
| two or more ENTRY strings | 32 | {'entry': 26, 'student': 6} |
| two or more EXPERIENCED strings | 0 | - |

## Examples: ENTRY + STUDENT (up to 10, random_state=42)

- ["Praktikum", "internship", "berufseinstieg"] -> student
- ["Praktikum", "internship", "berufseinstieg"] -> student
- ["Praktikum", "internship", "berufseinstieg"] -> student
- ["Entry", "internship"] -> student
- ["Werkstudent", "working student", "berufseinstieg"] -> student
- ["Entry", "Intern", "Full time"] -> student
- ["Werkstudent", "working student", "berufseinstieg"] -> student
- ["Entry", "Intern", "Full or part time"] -> student
- ["Praktikum", "internship", "berufseinstieg"] -> student
- ["Ausbildung", "apprenticeship", "berufseinstieg"] -> student

## Examples: EXPERIENCED + STUDENT (up to 10, random_state=42)

- ["Internship", "professional / experienced"] -> student
- ["Experienced", "Working student", "Part time"] -> student
- ["Werkstudent", "working student", "berufserfahren"] -> student
- ["Internship", "executive"] -> student
- ["Experienced", "Intern", "Part time"] -> student
- ["Praktikum", "internship", "berufserfahren"] -> student
- ["Werkstudent", "working student", "berufserfahren"] -> student
- ["Werkstudent", "working student", "berufserfahren"] -> student
- ["Ausbildung", "apprenticeship", "berufserfahren"] -> student
- ["Werkstudent", "working student", "berufserfahren"] -> student

## Examples: two or more ENTRY strings (up to 10, random_state=42)

- ["Trainee-programm", "traineeship", "berufseinstieg"] -> entry
- ["Trainee-programm", "traineeship", "berufseinstieg"] -> entry
- ["Trainee-programm", "traineeship", "hilfstätigkeit / student"] -> student
- ["Trainee-programm", "traineeship"] -> entry
- ["Trainee-programm", "traineeship", "hilfstätigkeit / student"] -> student
- ["Trainee-programm", "traineeship", "hilfstätigkeit / student"] -> student
- ["Trainee-programm", "traineeship", "hilfstätigkeit / student"] -> student
- ["Trainee-programm", "traineeship", "berufseinstieg"] -> entry
- ["Trainee-programm", "traineeship", "berufseinstieg"] -> entry
- ["Entry", "Trainee", "Full time"] -> entry
