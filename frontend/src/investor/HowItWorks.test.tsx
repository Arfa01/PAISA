import { render, screen, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { HowItWorks } from "./HowItWorks";

describe("HowItWorks", () => {
  it("explains data -> model -> prediction -> explanation in plain language without buy/sell wording", () => {
    render(<HowItWorks />);

    const region = screen.getByRole("region", { name: "How it works" });
    const items = within(region).getAllByRole("listitem");
    expect(items).toHaveLength(4);
    expect(items[0]).toHaveTextContent("Data");
    expect(items[1]).toHaveTextContent("Model");
    expect(items[2]).toHaveTextContent("Prediction");
    expect(items[3]).toHaveTextContent("Explanation");
    expect(region).toHaveTextContent(/not financial advice/i);
    expect(region).not.toHaveTextContent(/\bbuy\b|\bsell\b|\bSHAP\b/i);
  });
});
