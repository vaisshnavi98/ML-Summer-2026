# Weekly Mentor Review — Week X
**Dates:** Mon DD – Sun DD  
**Student:** ___________________  
**Mentor:** ___________________

---

## Code Review Checklist (Mentor fills this)

### Assignments submitted this week
| Assignment | Submitted | Runs clean | Tests pass | Grade |
|------------|-----------|------------|------------|-------|
| | | | | /100 |

### Code quality (mentor reviews GitHub)
- [ ] Commits are daily (not one giant commit)
- [ ] Commit messages are descriptive
- [ ] Functions have docstrings
- [ ] No hardcoded paths or magic numbers
- [ ] Notebooks have markdown cells explaining the analysis

---

## Technical Check-in Questions (Mentor asks these verbally)

### Week 1 questions
1. "Walk me through your `HardwareDataset.__iter__` implementation. Why is yield better than returning a list?"
2. "Show me your correlation heatmap. Which two counters are most correlated? Why does that make sense architecturally?"

### Week 2 questions
1. "Your random forest classifier got X% accuracy. What does the confusion matrix look like? Which class is harder to predict?"
2. "What's the difference between Pearson and Spearman correlation? When would Spearman be better?"

### Week 3 questions
1. "Show me your SHAP waterfall plot for the benchmark with the highest IPC. Explain each feature's contribution in architectural terms."
2. "You ran k-means with k=3. Why 3? What would change if you used k=5?"

### Week 4 questions
1. "Explain backpropagation without using the word 'gradient'."
2. "Your MLP got lower R² than XGBoost. Why? Is this surprising?"

### Week 5 questions
1. "Walk me through your LSTM's forward() method line by line."
2. "What does `lstm_out[:, -1, :]` do and why do you use the last timestep?"

### Week 6 questions
1. "Show me your hit rate comparison plot. On which benchmark does ML beat LRU the most? Why do you think that is?"
2. "Your quantized model is X% slower than expected. What could explain that?"

### Week 7 questions (capstone)
1. "What's the most important limitation of your approach? How would you fix it with more time?"
2. "If an Apple engineer asked you to deploy this in a real cache controller, what would you change first?"

---

## Student Self-Assessment

Rate honestly: 1 (struggling) to 5 (mastered)

| Concept | Self-rating | Mentor rating |
|---------|-------------|---------------|
| Python OOP | /5 | /5 |
| NumPy broadcasting | /5 | /5 |
| Random forest + feature importance | /5 | /5 |
| XGBoost + SHAP | /5 | /5 |
| PyTorch training loop | /5 | /5 |
| LSTM architecture | /5 | /5 |
| Cache replacement policies | /5 | /5 |

---

## Action Items for Next Week

From the mentor:
1. 
2. 
3. 

From the student:
1. 
2. 

---

## Overall Progress

**On track / Ahead / Behind** (circle one)

If behind: which days will be made up, and how?

Notes:
