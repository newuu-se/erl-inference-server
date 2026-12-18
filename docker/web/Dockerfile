# The train-das web app (Live page), built and served by nginx.
# The app's source comes from the "web" build context (compose: WEB_DIR, default ../train-das/web).
# nginx also forwards /api/ to the inference server, so the browser needs one address only.

FROM node:22-alpine AS build
WORKDIR /web
COPY --from=web package.json package-lock.json ./
RUN npm ci --no-audit --no-fund
# source only (the folder may also hold node_modules and dist from a local run)
COPY --from=web index.html vite.config.ts tsconfig.json tsconfig.app.json tsconfig.node.json ./
COPY --from=web src src
COPY --from=web public public
# the page's default server URL: the /api/ path of the address it was opened from
ENV VITE_API_URL=/api
RUN npx vite build

FROM nginx:1.27-alpine
COPY nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=build /web/dist /usr/share/nginx/html
EXPOSE 80
