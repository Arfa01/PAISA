const STEPS = [
  {
    number: "1",
    title: "Data",
    body: "Verified daily PSX price and volume history is converted into past-only technical indicators such as returns, moving averages, and volatility.",
  },
  {
    number: "2",
    title: "Model",
    body: "Candidate models are evaluated in chronological order, and the model with the strongest validation score is selected automatically.",
  },
  {
    number: "3",
    title: "Prediction",
    body: "Using market data through the latest completed session, the selected model estimates the probability of a higher close on the next trading session.",
  },
  {
    number: "4",
    title: "Explanation",
    body: "Each verified forecast is paired with feature attributions showing which historical inputs pushed that estimate up or down.",
  },
] as const;

export function HowItWorks() {
  return (
    <section className="iv-card iv-how" aria-labelledby="iv-how-title">
      <h2 id="iv-how-title">How it works</h2>
      <p>
        From verified market history to a next-session outlook in four steps: data,
        model, prediction, and explanation.
      </p>
      <ol className="iv-how-steps">
        {STEPS.map((step) => (
          <li key={step.title} className="iv-how-step">
            <span className="iv-how-num" aria-hidden="true">
              {step.number}
            </span>
            <h3>{step.title}</h3>
            <p>{step.body}</p>
          </li>
        ))}
      </ol>
      <small>
        Academic simulation only. Outputs describe model estimates on historical
        patterns and are not financial advice.
      </small>
    </section>
  );
}
