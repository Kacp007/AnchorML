import { expect } from "chai";
import { network } from "hardhat";

// ── helpers ───────────────────────────────────────────────────────────────────
const SAMPLE_HASH =
  "0xabcdef1234567890abcdef1234567890abcdef1234567890abcdef1234567890";
const DATASET_HASH =
  "0x1111111111111111111111111111111111111111111111111111111111111111";
const PROV_HASH =
  "0x2222222222222222222222222222222222222222222222222222222222222222";
const META_URI = "ipfs://manifest";

async function deploy(contractName) {
  const { ethers } = await network.connect();
  const [deployer, auditor] = await ethers.getSigners();
  const AccessFactory = await ethers.getContractFactory("AccessRegistry");
  const access = await AccessFactory.deploy(deployer.address, auditor.address);
  await access.waitForDeployment();

  const Factory = await ethers.getContractFactory(contractName);
  const instance = await Factory.deploy(await access.getAddress());
  await instance.waitForDeployment();
  return { instance, ethers, access };
}

// ── AIModelRegistry ───────────────────────────────────────────────────────────
describe("AIModelRegistry", function () {
  it("should register a model and increment count", async function () {
    const { instance } = await deploy("AIModelRegistry");
    const tx = await instance.registerModel(
      "TestModel", "1.0.0", SAMPLE_HASH, DATASET_HASH,
      '{"epochs":10}', 9500, "", "CNN", "A test model", PROV_HASH, META_URI
    );
    await tx.wait();
    expect(await instance.modelCount()).to.equal(1);
  });

  it("should return correct model data", async function () {
    const { instance } = await deploy("AIModelRegistry");
    await (await instance.registerModel(
      "TestModel", "1.0.0", SAMPLE_HASH, DATASET_HASH,
      '{"epochs":10}', 9500, "QmTest", "Transformer", "desc", PROV_HASH, META_URI
    )).wait();

    const m = await instance.getModel(1);
    expect(m.modelName).to.equal("TestModel");
    expect(m.modelVersion).to.equal("1.0.0");
    expect(m.modelHash).to.equal(SAMPLE_HASH);
    expect(m.datasetHash).to.equal(DATASET_HASH);
    expect(m.accuracy).to.equal(9500);
    expect(m.ipfsCid).to.equal("QmTest");
    expect(m.isActive).to.equal(true);
    expect(m.provenanceHash).to.equal(PROV_HASH);
    expect(m.metadataURI).to.equal(META_URI);
  });

  it("should reject empty model name", async function () {
    const { instance } = await deploy("AIModelRegistry");
    await expect(
      instance.registerModel("", "1.0.0", SAMPLE_HASH, DATASET_HASH,
        "{}", 0, "", "CNN", "", PROV_HASH, META_URI)
    ).to.be.revertedWith("Model name cannot be empty");
  });

  it("should reject empty model hash", async function () {
    const { instance, ethers } = await deploy("AIModelRegistry");
    await expect(
      instance.registerModel("M", "1.0.0", ethers.ZeroHash, DATASET_HASH,
        "{}", 0, "", "CNN", "", PROV_HASH, META_URI)
    ).to.be.revertedWith("Model hash cannot be empty");
  });

  it("should deactivate a model (owner only)", async function () {
    const { instance } = await deploy("AIModelRegistry");
    await (await instance.registerModel(
      "M", "1.0", SAMPLE_HASH, DATASET_HASH, "{}", 0, "", "CNN", "", PROV_HASH, META_URI
    )).wait();

    await (await instance.deactivateModel(1)).wait();
    const m = await instance.getModel(1);
    expect(m.isActive).to.equal(false);
  });

  it("should reject deactivation by non-owner", async function () {
    const { instance, ethers } = await deploy("AIModelRegistry");
    const [, other] = await ethers.getSigners();
    await (await instance.registerModel(
      "M", "1.0", SAMPLE_HASH, DATASET_HASH, "{}", 0, "", "CNN", "", PROV_HASH, META_URI
    )).wait();

    await expect(
      instance.connect(other).deactivateModel(1)
    ).to.be.revertedWith("Only owner can deactivate");
  });

  it("should verify model hash", async function () {
    const { instance } = await deploy("AIModelRegistry");
    await (await instance.registerModel(
      "M", "1.0", SAMPLE_HASH, DATASET_HASH, "{}", 0, "", "CNN", "", PROV_HASH, META_URI
    )).wait();

    expect(await instance.verifyModelHash(1, SAMPLE_HASH)).to.equal(true);
    expect(await instance.verifyModelHash(1, DATASET_HASH)).to.equal(false);
  });

  it("should track models by owner", async function () {
    const { instance, ethers } = await deploy("AIModelRegistry");
    const [owner] = await ethers.getSigners();
    await (await instance.registerModel(
      "A", "1.0", SAMPLE_HASH, DATASET_HASH, "{}", 0, "", "CNN", "", PROV_HASH, META_URI
    )).wait();
    await (await instance.registerModel(
      "B", "2.0", SAMPLE_HASH, DATASET_HASH, "{}", 0, "", "RNN", "", PROV_HASH, META_URI
    )).wait();

    const ids = await instance.getModelsByOwner(owner.address);
    expect(ids.length).to.equal(2);
  });

  it("should reject model registration from a read-only user", async function () {
    const { instance, ethers } = await deploy("AIModelRegistry");
    const [, , user] = await ethers.getSigners();
    await expect(instance.connect(user).registerModel(
      "Blocked", "1.0", SAMPLE_HASH, DATASET_HASH, "{}", 0, "", "CNN", "", PROV_HASH, META_URI
    )).to.be.revertedWithCustomError(instance, "AuditorRoleRequired")
      .withArgs(user.address);
  });
});

// ── ModelAudit ────────────────────────────────────────────────────────────────
describe("ModelAudit", function () {
  const RPT_HASH = "0xcccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc";

  it("should make the deployer the role administrator", async function () {
    const { access, ethers } = await deploy("ModelAudit");
    const [deployer] = await ethers.getSigners();
    const adminRole = await access.DEFAULT_ADMIN_ROLE();
    expect(await access.hasRole(adminRole, deployer.address)).to.equal(true);
  });

  it("should record an audit", async function () {
    const { instance } = await deploy("ModelAudit");
    await (await instance.recordAudit(
      1, "bias", "No bias detected", 95, RPT_HASH, true
    )).wait();
    expect(await instance.auditCount()).to.equal(1);
  });

  it("should return correct audit data", async function () {
    const { instance } = await deploy("ModelAudit");
    await (await instance.recordAudit(
      1, "performance", "Fast", 88, RPT_HASH, true
    )).wait();

    const a = await instance.getAudit(1);
    expect(a.modelId).to.equal(1);
    expect(a.auditType).to.equal("performance");
    expect(a.score).to.equal(88);
    expect(a.isPassed).to.equal(true);
  });

  it("should reject score > 100", async function () {
    const { instance } = await deploy("ModelAudit");
    await expect(
      instance.recordAudit(1, "bias", "ok", 101, RPT_HASH, true)
    ).to.be.revertedWith("Score must be between 0 and 100");
  });

  it("should allow only auditor to update", async function () {
    const { instance, ethers } = await deploy("ModelAudit");
    const [, other] = await ethers.getSigners();
    await (await instance.recordAudit(1, "bias", "ok", 90, RPT_HASH, true)).wait();

    await expect(
      instance.connect(other).updateAudit(1, "new result", 80)
    ).to.be.revertedWith("Only auditor can update");

    await (await instance.updateAudit(1, "updated", 85)).wait();
    const a = await instance.getAudit(1);
    expect(a.result).to.equal("updated");
    expect(a.score).to.equal(85);
  });

  it("should compute average score", async function () {
    const { instance } = await deploy("ModelAudit");
    await (await instance.recordAudit(1, "a", "r", 80, RPT_HASH, true)).wait();
    await (await instance.recordAudit(1, "b", "r", 100, RPT_HASH, true)).wait();
    expect(await instance.getAverageScore(1)).to.equal(90);
  });

  it("should let admin grant and revoke the auditor role", async function () {
    const { instance, ethers, access } = await deploy("ModelAudit");
    const [, , auditor] = await ethers.getSigners();
    const role = await access.AUDITOR_ROLE();

    await (await access.grantRole(role, auditor.address)).wait();
    expect(await access.hasRole(role, auditor.address)).to.equal(true);
    await (await instance.connect(auditor).recordAudit(
      1, "security", "ok", 90, RPT_HASH, true
    )).wait();

    await (await access.revokeRole(role, auditor.address)).wait();
    expect(await access.hasRole(role, auditor.address)).to.equal(false);
    await expect(
      instance.connect(auditor).recordAudit(
        1, "security", "blocked", 90, RPT_HASH, true
      )
    ).to.be.revertedWithCustomError(instance, "AuditorRoleRequired")
      .withArgs(auditor.address);
  });

  it("should reject an audit from an ordinary user", async function () {
    const { instance, ethers } = await deploy("ModelAudit");
    const [, , user] = await ethers.getSigners();

    await expect(
      instance.connect(user).recordAudit(
        1, "bias", "not allowed", 50, RPT_HASH, false
      )
    ).to.be.revertedWithCustomError(instance, "AuditorRoleRequired")
      .withArgs(user.address);
  });
});

// ── InferenceStore ────────────────────────────────────────────────────────────
describe("InferenceStore", function () {
  const INPUT_HASH =
    "0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
  const OUTPUT_HASH =
    "0xbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";

  it("should store a record and increment count", async function () {
    const { instance } = await deploy("InferenceStore");
    await (await instance.storeRecord(1, INPUT_HASH, OUTPUT_HASH)).wait();
    expect(await instance.recordCount()).to.equal(1);
  });

  it("should return correct record data", async function () {
    const { instance, ethers } = await deploy("InferenceStore");
    const [user] = await ethers.getSigners();
    await (await instance.storeRecord(1, INPUT_HASH, OUTPUT_HASH)).wait();

    const r = await instance.getRecord(1);
    expect(r.user).to.equal(user.address);
    expect(r.inputHash).to.equal(INPUT_HASH);
    expect(r.outputHash).to.equal(OUTPUT_HASH);
    expect(r.modelId).to.equal(1);
  });

  it("should reject empty input hash", async function () {
    const { instance, ethers } = await deploy("InferenceStore");
    await expect(
      instance.storeRecord(1, ethers.ZeroHash, OUTPUT_HASH)
    ).to.be.revertedWith("Input hash cannot be empty");
  });

  it("should reject empty output hash", async function () {
    const { instance, ethers } = await deploy("InferenceStore");
    await expect(
      instance.storeRecord(1, INPUT_HASH, ethers.ZeroHash)
    ).to.be.revertedWith("Output hash cannot be empty");
  });

  it("should reject empty model ID", async function () {
    const { instance } = await deploy("InferenceStore");
    await expect(
      instance.storeRecord(0, INPUT_HASH, OUTPUT_HASH)
    ).to.be.revertedWith("Model ID cannot be empty");
  });

  it("should verify matching hashes", async function () {
    const { instance } = await deploy("InferenceStore");
    await (await instance.storeRecord(1, INPUT_HASH, OUTPUT_HASH)).wait();

    expect(await instance.verifyRecord(1, INPUT_HASH, OUTPUT_HASH)).to.equal(true);
    expect(await instance.verifyRecord(1, OUTPUT_HASH, INPUT_HASH)).to.equal(false);
  });

  it("should track records by user", async function () {
    const { instance, ethers } = await deploy("InferenceStore");
    const [user, other] = await ethers.getSigners();
    await (await instance.storeRecord(1, INPUT_HASH, OUTPUT_HASH)).wait();
    await (await instance.storeRecord(2, INPUT_HASH, OUTPUT_HASH)).wait();

    const ids = await instance.getRecordsByUser(user.address);
    expect(ids.length).to.equal(2);

    const otherIds = await instance.getRecordsByUser(other.address);
    expect(otherIds.length).to.equal(0);
  });

  it("should emit RecordStored event", async function () {
    const { instance } = await deploy("InferenceStore");
    await expect(instance.storeRecord(1, INPUT_HASH, OUTPUT_HASH))
      .to.emit(instance, "RecordStored")
      .withArgs(1, await (await (await network.connect()).ethers.getSigners())[0].getAddress(), 1, INPUT_HASH, OUTPUT_HASH, (v) => v > 0n);
  });

  it("should reject inference storage from a read-only user", async function () {
    const { instance, ethers } = await deploy("InferenceStore");
    const [, , user] = await ethers.getSigners();
    await expect(instance.connect(user).storeRecord(1, INPUT_HASH, OUTPUT_HASH))
      .to.be.revertedWithCustomError(instance, "AuditorRoleRequired")
      .withArgs(user.address);
  });
});
