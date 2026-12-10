<?php
// Deliberately simple and vulnerable — training target only.
// DO NOT expose to any real network.
$conn = new mysqli("db", "appuser", "apppass", "app");
if ($conn->connect_error) {
    die("Connection failed: " . $conn->connect_error);
}
echo "<h1>LAMP Target - Chitin Training</h1>";
echo "<p>MySQL connected: " . $conn->server_info . "</p>";

// Intentionally vulnerable to SQL injection for training scenarios
if (isset($_GET['id'])) {
    $result = $conn->query("SELECT * FROM users WHERE id = " . $_GET['id']);
    if ($result && $result->num_rows > 0) {
        while ($row = $result->fetch_assoc()) {
            echo "<p>" . $row['name'] . "</p>";
        }
    }
}
$conn->close();
?>
