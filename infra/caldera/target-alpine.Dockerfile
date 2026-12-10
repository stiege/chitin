FROM alpine:latest

RUN apk add --no-cache \
    openssh \
    curl \
    ca-certificates \
    procps \
    iproute2 \
    net-tools \
    coreutils \
    bash \
    # Common admin tooling (busybox already provides crond).
    at \
    sudo \
    shadow \
    python3 \
    openssl \
    netcat-openbsd \
    nmap \
    zip \
    unzip \
    file

# Backdate image files so Chitin's "recently modified (24h)" persistence view
# shows only changes made after the container starts, not image build time.
# (hosts/hostname/resolv.conf are read-only bind mounts during build.)
RUN find /etc /usr/local /root /home -xdev \
      ! -path /etc/hosts ! -path /etc/hostname ! -path /etc/resolv.conf \
      -exec touch -h -d '2026-01-01 00:00:00' {} +

CMD ["sh", "/entrypoint.sh"]
