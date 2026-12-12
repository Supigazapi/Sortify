# User testing plan (Technical Report, section 8 / brief section 17)

> Fill this in with **real** sessions. Do not invent participants or answers.

## Goal
Check whether Sortify is useful and understandable for its target users
(people sorting household waste, e.g. students in a dorm or campus canteen),
and find practical limitations that offline test metrics don't show.

## Participants
Aim for 5–10 people from the target group. Record only non-identifying info.

| ID | Role (e.g. student, cleaner) | Recycles regularly? (Y/N) | Device used |
|---|---|---|---|
| P1 | | | |

## Procedure (about 10 minutes per person)
1. Short intro: "This app tells you which recycling category an item belongs to."
2. Give each participant **5 real items** (try to include at least one of each
   kind: paper, cardboard, plastic bottle, can, glass jar, and a non-recyclable
   item such as a chip bag).
3. For each item they take a photo in the app (any background they like).
4. Record the item, the true category, the app's prediction and confidence.
5. Ask the questionnaire below.

## Prediction log

| Participant | Item | True class | Predicted | Confidence | Background (plain/cluttered) | Correct? |
|---|---|---|---|---|---|---|
| P1 | | | | | | |

Real-world accuracy = correct / total photos. Compare it with the test-set
accuracy and with the "cluttered background" result in `results/robustness.csv`.

## Questionnaire (1 = strongly disagree, 5 = strongly agree)

| # | Statement | P1 | P2 | … | Avg |
|---|---|---|---|---|---|
| Q1 | The app was easy to use. | | | | |
| Q2 | I understood what the result meant. | | | | |
| Q3 | The confidence percentages / "Not sure" message were helpful. | | | | |
| Q4 | The predictions were correct most of the time. | | | | |
| Q5 | The app was fast enough. | | | | |
| Q6 | I would use this app when I'm unsure how to sort an item. | | | | |

Open questions:
- When did the app give a wrong or confusing answer?
- What would make you trust or use it more?
- Anything missing (e.g. "which bin does this go in" advice, more categories)?

## Summary (write after testing)
- Real-world accuracy: __ / __ (__%)
- Main usability findings:
- Main failure patterns (compare with the error analysis):
- Changes you would make:
