// Production / Docker build: the API is on the same origin. Nginx in the frontend container
// forwards /api/* to the PHP backend container, so no CORS is needed.
export const environment = {
  apiBase: ''
};
