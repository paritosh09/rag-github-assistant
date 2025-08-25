FROM node:20-alpine

WORKDIR /app

COPY frontend/package.json /app/package.json
RUN npm install --legacy-peer-deps

COPY frontend /app

ENV NEXT_TELEMETRY_DISABLED=1
ENV NODE_ENV=production

RUN npm run build

EXPOSE 3000
CMD ["npm", "start"]


