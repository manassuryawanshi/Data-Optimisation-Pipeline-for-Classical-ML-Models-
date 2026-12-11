import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import App from "../App";

describe("TabularOptima Frontend Integration", () => {
  it("renders dashboard, local Ollama status, and navigates across core pages", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn((url: string) => {
        if (url.includes("/api/health")) {
          return Promise.resolve({
            ok: true,
            status: 200,
            json: async () => ({
              status: "ok",
              app_name: "Intelligent Tabular Dataset Analysis & Optimisation System",
              version: "0.1.0",
              ollama_enabled: true,
              ollama_available: true,
              ollama_model: "qwen3:4b",
              ollama_model_ready: true,
              ollama_base_url: "http://localhost:11434",
            }),
          });
        }
        return Promise.resolve({
          ok: true,
          status: 200,
          json: async () => [],
        });
      })
    );

    render(<App />);
    expect(screen.getByText("TabularOptima")).toBeInTheDocument();
    await waitFor(() => {
      expect(screen.getByText("Online")).toBeInTheDocument();
      expect(screen.getByText("Ready")).toBeInTheDocument();
    });

    fireEvent.click(screen.getByText("Dataset Upload"));
    expect(screen.getByText("Dataset Upload & Preview")).toBeInTheDocument();

    fireEvent.click(screen.getByText("Semantic Analysis"));
    expect(screen.getByRole("heading", { name: "Semantic Analysis" })).toBeInTheDocument();

    fireEvent.click(screen.getByText("Recommendations"));
    expect(screen.getByRole("heading", { name: "Recommendation Review" })).toBeInTheDocument();
  });
});
