SELECT sq_predict(
  '{"feature":"overdue_days","threshold":30,"left":{"feature":"debt_ratio","threshold":0.4,"left":{"leaf":"low"},"right":{"leaf":"mid"}},"right":{"leaf":"high"}}'::jsonb,
  '{"overdue_days":12,"debt_ratio":0.55}'::jsonb
);
