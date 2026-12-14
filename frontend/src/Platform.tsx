import { App } from "./App";
import { apiClient } from "./api/client";
import { Investor } from "./investor/Investor";

export function Platform({ client = apiClient }) {
  return /^\/research\/?$/.test(window.location.pathname)
    ? <App client={client} />
    : <Investor client={client} />;
}
