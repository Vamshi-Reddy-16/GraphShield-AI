FROM node:20-alpine AS build
WORKDIR /app
COPY package.json package-lock.json ./
RUN npm ci
COPY . .
RUN npm run build

FROM nginx:1.27-alpine
COPY --from=build /app/dist /usr/share/nginx/html
RUN addgroup -S -g 10001 graphshield && adduser -S -u 10001 -G graphshield graphshield \
    && mkdir -p /var/run/nginx /var/lib/nginx /var/cache/nginx/client_temp /var/cache/nginx/proxy_temp /var/cache/nginx/fastcgi_temp /var/cache/nginx/uwsgi_temp /var/cache/nginx/scgi_temp \
    && sed -i -E 's#pid[[:space:]]+[^;]+;#pid /tmp/nginx.pid;#' /etc/nginx/nginx.conf \
    && chown -R graphshield:graphshield /usr/share/nginx/html /var/cache/nginx /var/lib/nginx /var/log/nginx /var/run/nginx /etc/nginx/conf.d \
    && printf 'server { listen 8080; root /usr/share/nginx/html; location / { try_files $uri $uri/ /index.html; } }\n' > /etc/nginx/conf.d/default.conf \
    && chown graphshield:graphshield /etc/nginx/conf.d/default.conf
USER 10001:10001
EXPOSE 8080
CMD ["nginx", "-g", "daemon off;"]
