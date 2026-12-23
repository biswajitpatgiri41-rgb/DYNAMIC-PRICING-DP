FROM node:22-alpine AS build
WORKDIR /app
RUN corepack enable
COPY apps/web/package.json apps/web/pnpm-lock.yaml ./
RUN pnpm install --frozen-lockfile
COPY apps/web .
RUN pnpm build

FROM node:22-alpine AS runtime
WORKDIR /app
ENV NODE_ENV=production
RUN corepack enable
COPY --from=build /app/public ./public
COPY --from=build /app/.next ./.next
COPY --from=build /app/package.json ./package.json
COPY --from=build /app/node_modules ./node_modules
RUN addgroup -S dpapp && adduser -S dpapp -G dpapp && chown -R dpapp:dpapp /app
EXPOSE 3000
USER dpapp
CMD ["pnpm","start","--","--hostname","0.0.0.0","--port","3000"]
