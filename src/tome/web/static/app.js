(() => {
  "use strict";

  const {
    state,
    ui,
    api,
    showToast,
    escapeHtml,
    applyState,
    openServiceLogModal,
  } = window.TomeApp;

  // Public workbench API consumed by settings.js and extensions.
  window.TomeWorkbench = {
    api,
    showToast,
    escapeHtml,
    applyState,
    openServiceLogModal,
    getState: () => state.data,
  };

  ui.wireUploadEvents();
  ui.wireReviewEvents();
  ui.wireCropperEvents();
  ui.wireSolveEvents();
  if (ui.wireDoctorEvents) ui.wireDoctorEvents();

  api("GET", "/api/state?probe=true")
    .then((st) => applyState(st))
    .catch((err) => showToast(`初始化失败: ${err.message}`));
  ui.connectSSE();
})();
