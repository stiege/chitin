FROM debian:bookworm

RUN apt-get update && apt-get install -y --no-install-recommends \
    openssh-server \
    curl \
    ca-certificates \
    net-tools \
    iproute2 \
    procps \
    coreutils \
    bash \
    # Common admin tooling, so atomic tests fail on detection logic rather
    # than missing binaries, and benign activity looks like a real server.
    cron \
    at \
    sudo \
    python3 \
    openssl \
    netcat-openbsd \
    nmap \
    zip \
    unzip \
    file \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /run/sshd

# Backdate image files so Chitin's "recently modified (24h)" persistence view
# shows only changes made after the container starts, not image build time.
# (hosts/hostname/resolv.conf are read-only bind mounts during build.)
RUN find /etc /usr/local /root /home -xdev \
      ! -path /etc/hosts ! -path /etc/hostname ! -path /etc/resolv.conf \
      -exec touch -h -d '2026-01-01 00:00:00' {} +

CMD ["bash", "/entrypoint.sh"]
