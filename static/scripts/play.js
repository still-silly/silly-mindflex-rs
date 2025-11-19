// i hate javascript
let myChart; // Make chart global
let maxValues = 50;

const canvas = document.querySelector("canvas"); // Set correct canvas size
canvas.width = window.innerWidth - (window.innerWidth * .4)
canvas.height = window.innerHeight - (window.innerHeight * .5)
Chart.defaults.color = '#232634';

// window.onresize = function () { location.reload(); }
// window.addEventListener('resize', function (event) { // TODO: Fix
//     console.log("Resize event!");
//     canvas.width = window.innerWidth
//     canvas.height = window.innerHeight
//     // initialRender();
// }, true);

const allData = [];

async function fetchDataAsync() {
    try {
        let response = "";
        if (document.URL.includes("graph-raw")) {
            response = await fetch('/raw-data');
        } else if (document.URL.includes("graph-predict")) {
            response = await fetch('/data-predict');
        }
        if (response.ok) {
            const raw = await response.json();
            console.log("Got raw data:", raw);

            if (document.URL.includes("graph-raw")) {
                delete raw["predict_1"];
                delete raw["predict_2"];
                delete raw["predict_3"];
                delete raw["predict_4"];
            }

            // Return data as an array
            return Array.isArray(raw) ? raw : [raw];
        } else {
            console.error('Failed to fetch data:', response.status);
            // setTimeout(() => {
            //     window.location.href = '/error';
            // }, 5000);
        }
    } catch (error) {
        // window.location.href = '/error';
        console.error('Error fetching data:', error);
    }

    return [];
}

async function updateChart() {
    const latestData = await fetchDataAsync(); // Wait for the async data fetch
    if (!latestData || !Array.isArray(latestData)) return;

    const properties = [
        "strength", "attention", "meditation",
        "delta", "theta",
        "low_alpha", "high_alpha",
        "low_beta", "high_beta",
        "low_gamma", "high_gamma"
    ];

    if (document.URL.includes("graph-predict")) {
        properties.push("predict_1");
        properties.push("predict_2");
        properties.push("predict_3");
        properties.push("predict_4");
    }

    allData.push(...latestData);

    // Limit number of data points
    if (allData.length > maxValues) {
        allData.splice(0, allData.length - maxValues);
    }

    console.log("Current allData: ", allData);

    myChart.data.labels = allData.map(item => item.index);

    properties.forEach((prop, i) => {
        const checkbox = document.getElementById(prop);
        if (checkbox && checkbox.checked) {
            console.log('Sample category-1 values:', allData.map(item => item['category-1']));

            myChart.data.datasets[i].data = allData.map(item => item[prop]);
            myChart.data.datasets[i].hidden = false;
        } else {
            myChart.data.datasets[i].hidden = true;
        }
    });

    if (allData.length >= maxValues) {
        myChart.update('none'); // Prevent animations when shifting the whole chart.
    } else {
        myChart.update();
    }

    scheduleNextUpdate();
}

function scheduleNextUpdate() {
    setTimeout(updateChart, 800); // Keep the interval here
}

async function initialRender() {
    const latestData = await fetchDataAsync(); // Wait for the async data fetch
    if (!latestData || !Array.isArray(latestData)) return;

    const properties = [
        "strength", "attention", "meditation",
        "delta", "theta",
        "low_alpha", "high_alpha",
        "low_beta", "high_beta",
        "low_gamma", "high_gamma"
    ];

    if (document.URL.includes("graph-predict")) {
        properties.push("predict_1");
        properties.push("predict_2");
        properties.push("predict_3");
        properties.push("predict_4");
    }

    allData.push(...latestData);

    const labels = latestData.map(item => item.index);

    const datasets = properties.map((prop, i) => ({
        label: prop.replace('_', ' ').replace(/\b\w/g, l => l.toUpperCase()),
        data: latestData.map(item => item[prop]),
        borderWidth: 1,
        borderColor: getColor(i),
        fill: false
    }));

    const ctx = document.getElementById('myChart').getContext('2d');
    myChart = new Chart(ctx, {
        type: 'line',
        data: {
            labels: labels,
            datasets: datasets
        },
        options: {
            scales: {
                y: { beginAtZero: true }
            }
        }
    });
}

async function fetchModelName() {
    try {
        const response = await fetch('/current-model-name');
        const modelName = await response.text(); // or use .json() if it's a JSON response
        const button = document.getElementById('modelButton');
        button.innerHTML = `<i class="fa fa-solid fa-home"></i> Current model: ${modelName}`;
    } catch (error) {
        console.error('Error fetching model name:', error);
    }
}

function getColor(i) {
    const colors = [
        'red', 'green', 'blue', 'orange', 'purple',
        'cyan', 'magenta', 'yellow', 'black', 'gray', 'brown', 'purple', 'cyan'
    ];
    return colors[i % colors.length];
}


function settingsPrompt() {
    maxValues = prompt("How many samples should be shown at once?", "50");
    if (maxValues == null || maxValues == "") {
        text = "User cancelled the prompt.";
    }
}

function home() {
    window.location.href = "/";
}

function sendShock(shockLvl) {
    fetch("/shock?power=" + shockLvl)
        .then((response) => response.json())
        .then((json) => console.log(json));
}

// document.getElementById("sendShock").onsubmit = function() {
//     fetch("/shock?power="+document.getElementById("shockLevel").value)
//     .then((response) => response.json())
//     .then((json) => console.log(json));
// }

function restartHeadset() {
    fetch("/restart-headset")
        .then((response) => response.json())
        .then((json) => console.log(json));
}

function eStop() {
    fetch("/stop")
        .then((response) => response.json())
        .then((json) => console.log(json));
}

window.addEventListener('DOMContentLoaded', fetchModelName);
initialRender().then(() => scheduleNextUpdate());


