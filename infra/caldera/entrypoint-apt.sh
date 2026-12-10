#!/usr/bin/env bash
# Entrypoint for debian/ubuntu caldera targets. Packages are baked in by the
# target Dockerfiles so this script only plants decoy artefacts + launches
# sandcat/sshd.
set -e

echo 'root:training' | chpasswd
sed -i 's/#PermitRootLogin.*/PermitRootLogin yes/' /etc/ssh/sshd_config

mkdir -p /root/.ssh
cat > /root/.bash_history <<'EOF'
ls -la /root
cd /opt/payroll
mysql -u admin -p'SuperSecret123!' prod_db < dump.sql
scp dump.sql bastion.internal:/tmp/
export AWS_ACCESS_KEY_ID=AKIAEXAMPLE7FAKE
export AWS_SECRET_ACCESS_KEY=abc123def456ghiFAKEKEY
rm -rf /tmp/dump.sql
EOF
chmod 600 /root/.bash_history

cat > /root/.ssh/known_hosts <<'EOF'
bastion.internal ssh-rsa AAAAB3NzaC1yc2EAAAADAQABAAAB... fake-bastion-key
gitlab.internal ssh-ed25519 AAAAC3NzaC1lZDI1NTE5... fake-gitlab-key
EOF
chmod 600 /root/.ssh/known_hosts

cat > /root/.ssh/id_rsa.pem <<'EOF'
-----BEGIN RSA PRIVATE KEY-----
MIIEowIBAAKCAQEA...TRAINING_FAKE_KEY_NEVER_USE...
-----END RSA PRIVATE KEY-----
EOF
chmod 600 /root/.ssh/id_rsa.pem

# A real server runs cron; it also lets cron-based techniques fire.
cron

# SANDCAT_GROUP lets parallel episodes target only their own agent.
(/tmp/sandcat -server http://caldera:8888 -group "${SANDCAT_GROUP:-red}" -v > /tmp/sandcat.log 2>&1) &

exec /usr/sbin/sshd -D
