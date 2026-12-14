import React from "react";
import ReactDOM from "react-dom/client";

import { Platform } from "./Platform";
import "./styles.css";

ReactDOM.createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <Platform />
  </React.StrictMode>,
);
