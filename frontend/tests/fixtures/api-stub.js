// Stand-in for src/lib/api.js in component tests (the real module pulls in Firebase).
const offline = async () => {
  throw new Error('network is not available in component tests');
};

export const reviseDeliverableStream = offline;
export const generatePitchStream = offline;
export const uploadDeliverableToDrive = offline;
export const openDownload = offline;
export const openSource = offline;
export const sendFeedback = offline;
export const submitMaterial = offline;
