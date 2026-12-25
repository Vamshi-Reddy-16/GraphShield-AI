FROM node:20-alpine AS build
WORKDIR /app
COPY package.json package-lock.json ./
RUN npm ci
COPY . .
RUN npm run build

FROM nginx:1.27-alpine
COPY --from=build /app/dist /usr/share/nginx/html
RUN addgroup -S graphshield && adduser -S graphshield -G graphshield \
    && mkdir -p /var/run/nginx /var/cache/nginx/client_temp \
    && sed -i 's#pid        /var/run/nginx.pid;#pid        /tmp/nginx.pid;#' /etc/nginx/nginx.conf \
    && chown -R graphshield:graphshield /usr/share/nginx/html /var/cache/nginx /var/log/nginx /var/run/nginx /etc/nginx/conf.d \
    && printf 'server { listen 8080; root /usr/share/nginx/html; location / { try_files $uri $uri/ /index.html; } }\n' > /etc/nginx/conf.d/default.conf \
    && chown graphshield:graphshield /etc/nginx/conf.d/default.conf
USER graphshield
EXPOSE 8080
CMD ["nginx", "-g", "daemon off;"]
