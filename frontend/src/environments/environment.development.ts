// Development (npm start on port 4201): the browser calls the PHP API on port 5001 directly,
// so the API's CORS rules are used.
export const environment = {
  apiBase: 'http://localhost:5001'
};
