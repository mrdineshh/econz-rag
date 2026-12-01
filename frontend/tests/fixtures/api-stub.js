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
export const convertPdfSource = offline;
export const fetchIngestion = offline;
export const fetchIngestionRun = offline;
export const markIngestionSeen = offline;
export const promoteIngestion = offline;
export const rollbackIngestion = offline;
export const runIngestion = offline;
export const uploadSource = offline;
export const submitBugReport = offline;
export const fetchAdminRequests = offline;
export const setRequestStatus = offline;
export const fetchAdminBugs = offline;
export const fetchBugImageUrl = offline;
export const setBugStatus = offline;
export const saveProfile = offline;
export const fetchMyRequests = async () => ({ requests: [] });
